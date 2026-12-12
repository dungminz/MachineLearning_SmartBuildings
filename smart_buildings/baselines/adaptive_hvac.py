"""Causal Adaptive HVAC controller (v06) with occupancy release & water reset.

Extracted from fork-of-smart-building1.ipynb (v06): preserves the v04 Causal
Adaptive HVAC core and adds empty-day/midday-safe occupancy release, holiday
and 2h-idle boiler reset to 310 K, and defensive action sanitization.
"""
from collections import deque
import math
import re
import numpy as np


class AdaptiveHVACPolicy:
    """Metadata-driven per-zone identification and feasible operating-point search."""
    AIR = 1207.2
    WATER = 125.4
    DISCHARGE = 308.15

    def __init__(self, building_meta_data, action_spec, margin=0.08,
                 water_target=345., gas_weight=.30, fit=True, recovery=1.,
                 reserve=.5, prestart=1., flow_search=False, arx=False):
        self.md = building_meta_data
        self.spec = action_spec
        self.margin = margin
        self.water_target = water_target
        self.gas_weight = gas_weight
        self.fit = fit
        self.recovery = recovery
        self.reserve = reserve
        self.prestart = prestart
        self.flow_search = flow_search
        self.arx = arx
        names = building_meta_data['observation_field_names']
        self.idx = {name: i for i, name in enumerate(names)}
        self.norm = building_meta_data['observation_normalization_metadata']
        self.anorm = building_meta_data.get('action_normalization_metadata', {})
        self.nc = building_meta_data['n_continuous_action']
        self.nd = building_meta_data['n_discrete_action']
        self.sat = list(building_meta_data['temp_indices'])
        self.pressure = list(building_meta_data['pressure_indices'])
        self.recirc = list(building_meta_data['recirculation_indices'])
        self.water = list(building_meta_data['water_indices'])
        key = lambda x: tuple(int(s) if s.isdigit() else s for s in re.split(r'(\d+)', str(x)))
        acts = building_meta_data['zone_action_indices']
        self.zones = sorted(acts, key=key)
        self.nz = len(self.zones)
        zi = {z: i for i, z in enumerate(self.zones)}
        self.temp_obs = np.array([self.idx[z + '_zone_air_temperature_sensor'] for z in self.zones])
        self.flow_obs = np.array([self.idx.get(z + '_supply_air_flowrate_setpoint', -1) for z in self.zones])
        self.damp = np.array([acts[z]['supply_air_damper_percentage_command'] for z in self.zones])
        self.valve = np.array([acts[z]['reheat_valve_percentage_command'] for z in self.zones])
        assignment = building_meta_data['ahu_zone_assignments']
        self.ahus = sorted(assignment, key=key)
        self.groups = [np.array([zi[r.replace('room_', 'VAV_')] for r in assignment[a]], int) for a in self.ahus]
        self.za = np.zeros(self.nz, int)
        for i, g in enumerate(self.groups):
            self.za[g] = i
        self.out_obs = [self.idx.get('ahs_' + a + '_outside_air_temperature_sensor') for a in self.ahus]
        self.w_obs = next((i for n, i in self.idx.items() if n.endswith('supply_water_temperature_sensor')), None)
        self.start = float(building_meta_data['morning_start_hour'])
        self.end = float(building_meta_data['evening_start_hour'])
        self.comfort = np.array(building_meta_data['comfort_temp_window'], float)
        self.eco = np.array(building_meta_data['eco_temp_window'], float)
        self.area, ua = self._geometry(building_meta_data.get('zone_map'))
        gain = .75 * np.clip(300000 / (3800 * self.area + 21000 * np.sqrt(self.area)), .08, 2.5)
        self.prior_gain = gain
        self.theta = np.zeros((self.nz, 6))
        self.theta[:, 0] = gain * self.area * .002
        self.theta[:, 1] = gain * ua * .020
        self.theta[:, 2:4] = [.18, .08]
        self.theta[:, 4] = gain * self.area * .008
        self.theta[:, 5] = gain
        self.P = np.broadcast_to(np.diag([.12, .20, .15, .15, .16, .8]), (self.nz, 6, 6)).copy()
        self.bias = np.zeros(self.nz)
        self.error = np.full(self.nz, .08)
        self.history = deque(maxlen=3)
        self.last_obs = None
        self.slow = None
        self.step = 0
        self.last_heat = -10000
        self.last_delta = np.zeros(self.nz)
        if self.arx:
            self.theta[:, 2] = .7
            self.theta[:, 3] = -.7 * gain

    def _geometry(self, grid):
        area = np.full(self.nz, 55.)
        ua = np.full(self.nz, 18.)
        if grid is None:
            return area, ua
        grid = np.asarray(grid)
        if grid.ndim != 2:
            return area, ua
        from scipy.ndimage import label
        lab, n = label(grid == 0)
        if n != self.nz:
            return area, ua
        counts = np.bincount(lab.ravel())[1:]
        edges = np.zeros(n + 1)
        for axis in [0, 1]:
            for shift in [-1, 1]:
                adjacent = np.roll(grid, shift, axis=axis)
                beyond = np.roll(grid, shift * 2, axis=axis)
                exposed = ((adjacent == 2) | ((adjacent == 1) & (beyond == 2))) & (lab > 0)
                edges += np.bincount(lab[exposed], minlength=n + 1)
        for j, z in enumerate(self.zones):
            number = int(re.search(r'(\d+)$', z).group())
            area[j] = max(1., .04 * counts[number - 1])
            ua[j] = max(.5, edges[number] * .6 * 1.3)
        return area, ua

    def _read(self, obs, index, kind, fallback):
        if index is None:
            return fallback
        v = float(obs[index])
        if 150 < v < 450:
            return v
        n = self.norm.get(kind, {})
        v = v * float(n.get('sample_std', 1.)) + float(n.get('sample_mean', fallback))
        return v if np.isfinite(v) and 150 < v < 450 else fallback

    def _clock(self, obs):
        return math.atan2(obs[self.idx['hod_sin_000']], obs[self.idx['hod_cos_000']]) % (2 * math.pi) * 12 / math.pi

    def _features(self, t, outside, mode, slow):
        neighbor = np.zeros(self.nz)
        for g in self.groups:
            neighbor[g] = np.average(t[g], weights=self.area[g])
        return np.column_stack([np.ones(self.nz), np.clip((outside - t) / 20, -5, 5),
                                np.clip((slow - t) / 5, -5, 5), np.clip((neighbor - t) / 5, -5, 5),
                                np.full(self.nz, float(mode))])

    def _drift(self, t, outside, mode, observing=False):
        if self.arx:
            delta = self.last_delta if observing else t - self.current_measured
            h = (self.history[-2] if len(self.history) > 1 else None) if observing else (self.history[-1] if self.history else None)
            power = np.zeros(self.nz) if h is None else h['G'] * (h['sa'] - t) + h['Q']
            f = self._storage_features(t, outside, mode, delta, power)
            return np.clip((np.sum(self.theta[:, :5] * f, axis=1) + self.bias) / (1 + self.theta[:, 1] / 20), -5, 5)
        return np.clip(np.sum(self.theta[:, :5] * self._features(t, outside, mode, self.slow), axis=1) + self.bias, -5, 5)

    def _storage_features(self, t, outside, mode, delta, power):
        return np.column_stack([np.ones(self.nz), np.clip((outside - t) / 20, -5, 5),
                                np.clip(delta, -8, 8), np.clip(power / 1000, -100, 100),
                                np.full(self.nz, float(mode))])

    def _response(self):
        return self.theta[:, 5] / (1 + self.theta[:, 1] / 20) if self.arx else self.theta[:, 5]

    def _update_storage(self, t):
        if self.last_obs is None or len(self.history) < 2:
            return
        h = self.history[-2]
        prev = self.history[-3] if len(self.history) > 2 else None
        past_power = np.zeros(self.nz) if prev is None else prev['G'] * (prev['sa'] - self.last_obs) + prev['Q']
        f = self._storage_features(self.last_obs, h['oat'], h['mode'], self.last_delta, past_power)
        multiplier = 1 + self.theta[:, 1] / 20
        g = self.theta[:, 5] / 1000
        pred = (multiplier * self.last_obs + np.sum(self.theta[:, :5] * f, axis=1) + self.bias + g * (h['G'] * h['sa'] + h['Q'])) / (multiplier + g * h['G'])
        self.error = .94 * self.error + .06 * np.minimum(np.abs(t - pred), 2)
        f = self._storage_features(t, h['oat'], h['mode'], self.last_delta, past_power)
        power = (h['G'] * (h['sa'] - t) + h['Q']) / 1000
        x = np.column_stack([f, power])
        dy = t - self.last_obs
        good = np.isfinite(x).all(axis=1) & (np.abs(dy) <= 8)
        if self.fit and good.any():
            p = self.P[good]
            norm = np.max(np.sum(np.abs(p), axis=2), axis=1)
            p *= np.minimum(1., 10 / np.maximum(norm, 1e-9))[:, None, None]
            px = np.einsum('nij,nj->ni', p, x[good])
            k = px / (.997 + np.sum(x[good] * px, axis=1))[:, None]
            innovation = np.clip(dy[good] - self.bias[good] - np.sum(x[good] * self.theta[good], axis=1), -2, 2)
            proposed = self.theta[good] + k * innovation[:, None]
            lower = np.broadcast_to([-2., 0., 0., -4., 0., 0.], proposed.shape).copy()
            upper = np.broadcast_to([2., 10., .99, 0., 2., 1.], proposed.shape).copy()
            lower[:, 5] = .25 * self.prior_gain[good]
            upper[:, 5] = 4 * self.prior_gain[good]
            proposed = np.clip(proposed, lower, upper)
            proposed[:, 3] = np.maximum(proposed[:, 3], -.99 * proposed[:, 5])
            self.theta[good] = proposed
            p = (p - np.einsum('ni,nj->nij', k, px)) / .997
            self.P[good] = (p + p.transpose(0, 2, 1)) / 2
        self.bias = np.clip(.65 * self.bias + .35 * np.clip(dy - np.sum(self.theta * x, axis=1), -5, 5), -5, 5)
        self.last_delta = dy

    def _update(self, t):
        if self.arx:
            return self._update_storage(t)
        if self.last_obs is None or len(self.history) < 2:
            return
        h = self.history[-2]
        f = self._features(self.last_obs, h['oat'], h['mode'], h['slow'])
        g = self.theta[:, 5] / 1000
        pred = (self.last_obs + np.sum(self.theta[:, :5] * f, axis=1) + self.bias + g * (h['G'] * h['sa'] + h['Q'])) / (1 + g * h['G'])
        self.error = .94 * self.error + .06 * np.minimum(np.abs(t - pred), 2.)
        power = (h['G'] * (h['sa'] - t) + h['Q']) / 1000
        x = np.column_stack([f, power])
        dy = t - self.last_obs
        good = np.isfinite(x).all(axis=1) & np.isfinite(dy) & (np.abs(dy) <= 3)
        if self.fit and good.any():
            p = self.P[good]
            norm = np.max(np.sum(np.abs(p), axis=2), axis=1)
            p *= np.minimum(1., 20 / np.maximum(norm, 1e-9))[:, None, None]
            px = np.einsum('nij,nj->ni', p, x[good])
            k = px / (.997 + np.sum(x[good] * px, axis=1))[:, None]
            innovation = np.clip(dy[good] - self.bias[good] - np.sum(x[good] * self.theta[good], axis=1), -2, 2)
            proposed = self.theta[good] + k * innovation[:, None]
            low = np.zeros_like(proposed)
            high = np.broadcast_to([2., 5., 2., 2., 2., 1.], proposed.shape).copy()
            low[:, 0] = -2
            low[:, 5] = .5 * self.prior_gain[good]
            high[:, 5] = 1.5 * self.prior_gain[good]
            self.theta[good] = np.clip(proposed, low, high)
            p = (p - np.einsum('ni,nj->nij', k, px)) / .997
            self.P[good] = (p + p.transpose(0, 2, 1)) / 2
        residual = np.clip(dy - np.sum(self.theta * x, axis=1), -5, 5)
        self.bias = np.clip(.65 * self.bias + .35 * residual, -5, 5)

    def _targets(self, obs, t):
        now = bool(obs[self.idx['comfort_mode_now']] > .5)
        soon = bool(obs[self.idx['comfort_mode_soon']] > .5)
        hour = self._clock(obs)
        occupied = float(obs[self.idx['num_occupants']]) if 'num_occupants' in self.idx else 1.
        if now and not (occupied == 0 and .5 - 1e-6 <= (hour - self.start) % 24 < (self.end - self.start) % 24):
            padding = self.margin + np.clip(self.reserve * (self.error - .08), 0, .25)
            padding = np.where(self.error < .01, padding - self.margin * .5, padding)
            lo = self.comfort[0] + padding
            hi = self.comfort[1] - padding
        elif soon and not now:
            remaining = (self.start - hour) % 24
            progress = np.clip(1 - remaining / self.prestart, 0, 1)
            lo = np.full(self.nz, self.eco[0] + progress * (self.comfort[0] - self.eco[0]) + self.margin)
            hi = np.full(self.nz, self.eco[1] + progress * (self.comfort[1] - self.eco[1]) - self.margin)
        else:
            lo = np.full(self.nz, 274.)
            hi = np.full(self.nz, 307.)
        lo = np.minimum(lo, t + np.maximum(lo - t, 0) / self.recovery)
        hi = np.maximum(hi, t - np.maximum(t - hi, 0) / self.recovery)
        return lo, hi, now

    def _encode(self, kind, value, bounds):
        spec = self.anorm.get(kind)
        if spec is None:
            spec = next((v for k, v in self.anorm.items() if k.endswith(kind)), {})
        a = spec.get('min_native_value', bounds[0])
        b = spec.get('max_native_value', bounds[1])
        return np.clip(2 * (np.asarray(value) - a) / (b - a) - 1, -1, 1)

    def get_action(self, obs):
        obs = np.asarray(obs, float)
        norm = self.norm['zone_air_temperature_sensor']
        raw = obs[self.temp_obs]
        measured = np.where(raw > 150, raw, raw * norm['sample_std'] + norm['sample_mean'])
        measured = np.where(np.isfinite(measured), measured, 294. if self.last_obs is None else self.last_obs)
        self.current_measured = measured
        if self.slow is None:
            self.slow = measured.copy()
        self._update(measured)
        outside = np.array([self._read(obs, i, 'outside_air_temperature_sensor', 290.) for i in self.out_obs])
        t = measured.copy()
        if self.history:
            h = self.history[-1]
            drift = self._drift(t, h['oat'], h['mode'], observing=True)
            gain = self._response() / 1000
            t = (t + drift + gain * (h['G'] * h['sa'] + h['Q'])) / (1 + gain * h['G'])
            t = np.clip(t, measured - 8, measured + 8)
        lo, hi, mode = self._targets(obs, t)
        drift = self._drift(t, outside[self.za], mode)
        flow = np.full(self.nz, 2.)
        valid = self.flow_obs >= 0
        flow[valid] = obs[self.flow_obs[valid]]
        flow = np.where(np.isfinite(flow) & (flow > 0), np.clip(flow, .01, 100), 2.)
        tw = self._read(obs, self.w_obs, 'supply_water_temperature_sensor', 340.)
        c = np.full(self.nc, -1., np.float32)
        b = np.zeros(self.nd, np.int32)
        G = np.zeros(self.nz)
        Q = np.zeros(self.nz)
        sa = outside[self.za].copy()
        for i, ids in enumerate(self.groups):
            run, sat, p, rec, damper, gg, ss, qq = self._search(ids, t, drift, lo, hi, flow, outside[i], tw)
            b[i] = run
            c[self.sat[i]] = self._encode(self.ahus[i] + '_supply_air_temperature_setpoint', sat, (285, 305))
            c[self.pressure[i]] = self._encode(self.ahus[i] + '_supply_air_static_pressure_setpoint', p, (0, 2000))
            c[self.recirc[i]] = self._encode(self.ahus[i] + '_recirculation_percentage_command', rec, (0, 1))
            c[self.damp[ids]] = self._encode('supply_air_damper_percentage_command', damper, (0, 1))
            G[ids], sa[ids], Q[ids] = gg, ss, qq
        if np.any(Q > 10) or np.any(t + drift < lo):
            self.last_heat = self.step
        needs = Q / (self.WATER * np.maximum(tw - sa, 1))
        dp = float(np.clip(np.max(needs) ** 2 * 1.001, 0, 20))
        valves = np.clip(needs / np.sqrt(dp), 0, 1) if dp > 1e-8 else np.zeros(self.nz)
        b[-1] = dp > 1e-8
        c[self.valve] = self._encode('reheat_valve_percentage_command', valves, (0, 1))
        if self.water:
            target = self.water_target if self.step - self.last_heat < 864 else 310.
            c[self.water[0]] = self._encode('supply_water_temperature_setpoint', target, (310, 350))
        if len(self.pressure) > len(self.groups):
            c[self.pressure[-1]] = self._encode('differential_pressure_setpoint', dp, (0, 20))
        Q = np.minimum(self.WATER * np.sqrt(dp) * valves * np.maximum(tw - sa, 0), G * np.maximum(self.DISCHARGE - sa, 0))
        self.history.append(dict(G=G, sa=sa, Q=Q, oat=outside[self.za], mode=mode, slow=self.slow.copy()))
        self.slow += (t - self.slow) / 48
        self.last_obs = measured.copy()
        self.step += 1
        return {'continuous_action': np.clip(np.nan_to_num(c, nan=-1.), -1, 1).astype(np.float32),
                'discrete_action': b}


BasePolicy = AdaptiveHVACPolicy


class Supervisor(BasePolicy):
    def __init__(self, building_meta_data, action_spec, cold_clip=8.,
                 arrival_lead=.25, size_power=.5, **kwargs):
        super().__init__(building_meta_data, action_spec, **kwargs)
        self.cold_clip = cold_clip
        self.arrival_lead = arrival_lead
        self.size_scale = np.clip((np.median(self.area) / self.area) ** size_power, .5, 2.)
        self._seen_this_window = False
        self._empty_steps = 0
        self._released = False

    def _drift(self, t, outside, mode, observing=False):
        if self.arx:
            return super()._drift(t, outside, mode, observing)
        raw = np.sum(self.theta[:, :5] * self._features(t, outside, mode, self.slow), axis=1) + self.bias
        return np.clip(raw, -self.cold_clip, 5.)

    def _is_released(self, obs, now, hour):
        if not now:
            self._seen_this_window = False
            self._empty_steps = 0
            self._released = False
            return False
        occupied = float(obs[self.idx['num_occupants']]) if 'num_occupants' in self.idx else 1.
        if occupied > 0.:
            self._seen_this_window = True
            self._empty_steps = 0
            self._released = False
            return False
        self._empty_steps += 1
        if self._released:
            return True
        elapsed = (hour - self.start) % 24.
        in_window = elapsed < (self.end - self.start) % 24.
        # Keep v4's 0.5h release for empty holidays, but guard morning if people already arrived.
        if not self._seen_this_window:
            if elapsed >= 0.5 - 1e-6 and in_window:
                self._released = True
        elif hour >= 12.0 and in_window and self._empty_steps >= 3:
            self._released = True
        return self._released

    def _targets(self, obs, t):
        now = bool(obs[self.idx['comfort_mode_now']] > .5)
        soon = bool(obs[self.idx['comfort_mode_soon']] > .5)
        hour = self._clock(obs)
        released = self._is_released(obs, now, hour)
        if now and not released:
            padding = self.margin + np.clip(self.reserve * (self.error - .08), 0, .25)
            padding = np.where(self.error < .01, padding - self.margin * .5, padding)
            lo = self.comfort[0] + padding
            hi = self.comfort[1] - padding
            shift = self.margin * (self.size_scale - 1)
            lo = lo + shift
            hi = hi - shift
        elif soon and not now:
            remaining = (self.start - hour) % 24
            progress = np.clip(1 - remaining / self.prestart, 0, 1)
            lo = np.full(self.nz, self.eco[0] + progress * (self.comfort[0] - self.eco[0]) + self.margin)
            hi = np.full(self.nz, self.eco[1] + progress * (self.comfort[1] - self.eco[1]) - self.margin)
            full = self.comfort[0] + self.margin * self.size_scale
            target = np.minimum(full, t + np.maximum(full - t, 0) / self.recovery)
            lo = np.where(remaining <= self.arrival_lead * self.size_scale, np.maximum(lo, target), lo)
        else:
            lo = np.full(self.nz, 274.)
            hi = np.full(self.nz, 307.)
        lo = np.minimum(lo, t + np.maximum(lo - t, 0) / self.recovery)
        hi = np.maximum(hi, t - np.maximum(t - hi, 0) / self.recovery)
        return lo, hi, now


class EarlyRecoveryPolicy(Supervisor):
    def __init__(self, building_meta_data, action_spec, **kwargs):
        super().__init__(building_meta_data, action_spec, **kwargs)
        self.early_mask = None

    def _targets(self, obs, t):
        lo, hi, now = super()._targets(obs, t)
        hour = self._clock(obs)
        remaining = (self.start - hour) % 24
        if now or remaining > 2.:
            self.early_mask = None
            return lo, hi, now
        if 'dow_sin_000' not in self.idx or 'dow_cos_000' not in self.idx:
            return lo, hi, now
        angle = math.atan2(obs[self.idx['dow_sin_000']], obs[self.idx['dow_cos_000']]) % (2 * math.pi)
        weekday = int(round(angle * 7 / (2 * math.pi))) % 7
        if weekday >= 5:
            return lo, hi, now
        if self.early_mask is None:
            self.early_mask = np.zeros(self.nz, bool)
            for ids in self.groups:
                self.early_mask[ids] = float(np.mean(self.comfort[0] - t[ids])) > 6.
        progress = np.clip(1 - remaining / 2., 0, 1)
        target = self.eco[0] + progress * (self.comfort[0] - self.eco[0]) + self.margin
        target = np.minimum(target, t + np.maximum(target - t, 0) / self.recovery)
        lo = np.where(self.early_mask, np.maximum(lo, target), lo)
        return lo, hi, now


class AirflowController(EarlyRecoveryPolicy):
    """Estimate mixed-air temperature from predicted VAV airflows."""

    RECIRCULATION = np.array([0.0, 0.175, 0.35, 0.525, 0.7])

    def _search(self, ids, t, drift, lo, hi, flow, oat, tw):
        zone_temp = t[ids]
        free_temp = zone_temp + drift[ids]
        lower, upper = lo[ids], hi[ids]
        gain = self._response()[ids] / 1000
        design_flow = flow[ids]
        heat = np.maximum(lower - free_temp, 0) / gain
        cool = np.maximum(free_temp - upper, 0) / gain
        off_error = np.maximum(lower - free_temp, 0) + np.maximum(free_temp - upper, 0)
        if not np.any(off_error):
            return self._off_candidate(len(ids), oat)

        setpoints = np.arange(285., 305.01, 0.5)
        recirc_choices = self.RECIRCULATION if oat < np.max(zone_temp) else self.RECIRCULATION[-1:]
        sat = np.repeat(setpoints, len(recirc_choices))
        recirc = np.tile(recirc_choices, len(setpoints))
        return_air = np.full(sat.shape, np.average(zone_temp, weights=design_flow))
        heating_flow = heat / (self.AIR * np.maximum(self.DISCHARGE - lower, 0.5))
        for _ in range(3):
            mixed = recirc * return_air + (1 - recirc) * oat
            supply = np.minimum(mixed, sat)[:, None]
            cooling_flow = cool / (self.AIR * np.maximum(upper - supply, 0.05))
            coil_limit = self.WATER * np.sqrt(20) * np.maximum(tw - supply, 0)
            bounded_heat_flow = np.minimum(
                heating_flow, coil_limit / (self.AIR * np.maximum(self.DISCHARGE - supply, 0.1))
            )
            need = np.maximum(cooling_flow, bounded_heat_flow)
            pressure = np.clip(2000 * np.max(need / design_flow, axis=1) ** 2, 200, 2000)
            available = design_flow * np.sqrt(pressure[:, None] / 2000)
            dampers = np.clip(need / available, 0.1, 1)
            airflow = dampers * available
            return_air = (airflow @ zone_temp) / airflow.sum(axis=1)

        mixed = recirc * return_air + (1 - recirc) * oat
        supply = np.minimum(mixed, sat)[:, None]
        conductance = self.AIR * airflow
        coil_limit = self.WATER * np.sqrt(20) * np.maximum(tw - supply, 0)
        reheat = np.clip(
            (lower - free_temp) / gain + conductance * (lower - supply),
            0,
            np.minimum(conductance * np.maximum(self.DISCHARGE - supply, 0), coil_limit),
        )
        predicted = (free_temp + gain * (conductance * supply + reheat)) / (1 + gain * conductance)
        error = np.maximum(lower - predicted, 0) + np.maximum(predicted - upper, 0)
        electricity = airflow.sum(axis=1) * (
            pressure * (2 - recirc) / 0.9 + self.AIR * np.maximum(mixed - sat, 0) / 3.5
        )
        cost = electricity + self.gas_weight * reheat.sum(axis=1) + 65000 * (error + 2 * error ** 2).sum(axis=1)
        best = np.argmin(cost)
        if 65000 * np.sum(off_error + 2 * off_error ** 2) <= cost[best]:
            return self._off_candidate(len(ids), oat)
        return (
            1, sat[best], pressure[best], recirc[best], dampers[best],
            conductance[best], np.full(len(ids), supply[best, 0]), reheat[best],
        )

    @staticmethod
    def _off_candidate(size, oat):
        zeros = np.zeros(size)
        return 0, 305., 0., 0.7, np.full(size, 0.1), zeros, np.full(size, oat), zeros


class WaterResetController(AirflowController):
    """Reset boiler temperature using demand, plus holiday-release & 2h-idle drop to 310 K."""

    def __init__(self, building_meta_data, action_spec):
        super().__init__(building_meta_data, action_spec)
        self.heating_demand = 0.0
        self._last_boiler_step = -10000

    def get_action(self, obs):
        action = super().get_action(obs)
        if not self.water:
            return action
        water = self._read(obs, self.w_obs, "supply_water_temperature_sensor", 335.)
        supply = self.history[-1]["sa"]
        demand = np.max(self.history[-1]["Q"] / (self.WATER * np.sqrt(20)) + supply)
        uses_heat = bool(action["discrete_action"][-1])
        if uses_heat:
            self.heating_demand = max(float(demand), self.heating_demand)
            self._last_boiler_step = self.step
        self.heating_demand *= 0.985

        now = bool(obs[self.idx["comfort_mode_now"]] > 0.5)
        soon = bool(obs[self.idx["comfort_mode_soon"]] > 0.5)
        active_schedule = (now and not self._released) or soon
        idle_long = (self.step - self._last_boiler_step) >= 24

        if not uses_heat and (not active_schedule or idle_long):
            target = 310.0
        else:
            target = np.clip(318. + max(self.heating_demand - 290., 0.), 318., 350.)
            if uses_heat and demand >= water - 3.:
                target = 350.
        action["continuous_action"][self.water[0]] = self._encode(
            "supply_water_temperature_setpoint", target, (310, 350)
        )
        return action


Controller = WaterResetController


def sanitize_action(action, nc, nd, action_spec=None):
    """Ensure action conforms to bounds, shapes, and dtypes."""
    c_min, c_max = -1.0, 1.0
    if isinstance(action_spec, dict) and "continuous_action" in action_spec:
        cspec = action_spec["continuous_action"]
        c_min = getattr(cspec, "minimum", c_min)
        c_max = getattr(cspec, "maximum", c_max)
    c = np.asarray(action.get("continuous_action", np.zeros(nc, np.float32)), dtype=np.float32).reshape(nc)
    c = np.clip(np.nan_to_num(c, nan=0.0, posinf=c_max, neginf=c_min), c_min, c_max).astype(np.float32)

    b = np.asarray(action.get("discrete_action", np.zeros(nd, np.int32)), dtype=np.int32).reshape(nd)
    b = np.clip(b, 0, 1).astype(np.int32)
    return {"continuous_action": c, "discrete_action": b}

