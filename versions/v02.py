"""v02 tối ưu theo reward, ước lượng số người và chuẩn bị trước giờ mở (tham chiếu v2)."""

from collections import deque
import math
from typing import NamedTuple

import numpy as np

from versions._thermal import ThermalController, mesh


class AirPlan(NamedTuple):
    running: int
    settings: tuple
    damper: np.ndarray
    air: np.ndarray
    supply: float
    heat: np.ndarray
    chiller: float = 0.


class ZoneGroup(NamedTuple):
    ids: np.ndarray
    temp: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    load: np.ndarray
    mass: np.ndarray
    outside: float
    water: float
    flow: np.ndarray
    weights: np.ndarray


def comfort_loss(temp, lo, hi):
    error = np.maximum(lo - temp, 0) + np.maximum(temp - hi, 0)
    return np.where(error <= 5, error, 5 + .2 * (error - 5)**2)


class RewardController(ThermalController):
    initial_noise = .025
    noise_rate = .06
    carbon = np.array([
        88.19666493, 87.79190866, 87.87607686, 87.83054163, 88.00279618, 88.19648183,
        89.70663283, 93.97947901, 98.85868291, 100.7853521, 101.3866866, 101.7795612,
        102.5919168, 103.4403736, 104.1380294, 104.7359292, 102.0714466, 97.04226176,
        93.57895651, 92.46355045, 91.72914657, 90.69209747, 89.76552213, 88.99950995,
    ]) / 1000
    schedule_advance = 0.
    water_min, water_max = 310., 350.
    prewarm_limit, prewarm_buffer = 1.05, .35

    def __init__(self, building_meta_data, action_spec):
        super().__init__(building_meta_data, action_spec)
        self.soon_sensor = self.col.get("comfort_mode_soon")
        self.counts, self.signatures, self.arrivals = deque(maxlen=3), deque(maxlen=400), deque(maxlen=15)
        self.departures = np.zeros(self.nz, dtype=int)
        self.release = np.zeros(self.nz, dtype=bool)
        self.partial = self.release.copy()
        self.occupancy = np.zeros(self.nz)
        self.invalid_count = self.leaving = self.invalid_day = False
        self.was_open = self.arrival_checked = self.had_people = self.preconditioned = False
        self.peak = self.cool_ewma = self.heat_ewma = 0.
        self.expected_arrival, self.lead_scale, self.prewarm = self.start, 1., 310.

    def until_open(self, hour, day):
        wait = super().until_open(hour, day)
        if day is None:
            return 0. if wait > 23.96 else wait
        return max(0., self.start - hour) if day < 5 and hour <= self.start + .03 else wait

    def occupant_count(self, obs):
        if self.people_sensor is None or not np.isfinite(obs[self.people_sensor]):
            return None
        value = float(obs[self.people_sensor])
        if value < -.01:
            raw = 126 * value + 125
            return float(max(0, round(raw))) if raw >= -.05 and abs(raw - round(raw)) < .01 else None
        return float(max(0, round(value))) if abs(value - round(value)) <= .0001 else max(0., value)

    def balance_occupancy(self, count, capacity):
        self.occupancy = np.clip(self.occupancy, 0, capacity)
        total = self.occupancy.sum()
        if count <= 0:
            self.occupancy.fill(0)
        elif total - count > 1e-6:
            self.occupancy *= count / total
        elif count - total > 1e-6:
            room = np.maximum(capacity - self.occupancy, 0.)
            self.occupancy += (count - total) * (room / room.sum() if room.sum() > 1e-9 else 1 / max(1, self.nz))

    def occupancy_signal(self, signal):
        error, sensitivity, mode_change = signal
        watts = -error / (70 * sensitivity)
        relative = watts - np.median(watts)
        for group in self.groups:
            if group.size >= 4:
                relative[group] = watts[group] - np.median(watts[group])
        return relative, mode_change

    def credit_departures(self, moved, capacity, signal):
        relative, mode_change = self.occupancy_signal(signal)
        if moved == 1 and self.nz >= 3:
            second, top = np.sort(relative)[-2:]
            spread = 1.4826 * np.median(abs(relative))
            if .30 < top < 3 and top > 8 * max(spread, .001) and top > 3 * max(second, 0):
                self.signatures.append(top)
        share = min(1, len(self.signatures) / 5)
        size = np.clip(1 - share + share * np.median(self.signatures), .45, 2) if share else 1.
        people = relative / size
        rounded = np.rint(people)
        if (self.invalid_day or 1.4826 * np.median(abs(people)) > .30
                or np.any((people > .45) & (people < .62))
                or np.any((people > 1.5) & (abs(people - rounded) > .42))):
            return
        credit = np.where(people < .62, 0, np.where(people <= 1.5, 1, rounded)).astype(int)
        if credit.sum() == moved and np.all(self.departures + credit <= capacity):
            self.departures += credit
            self.occupancy = np.maximum(0., self.occupancy - credit)
            if not mode_change:
                self.load -= 35 * credit

    def track_people(self, count, signal):
        if self.invalid_count or self.people_sensor is None:
            return
        if count is None:
            self.invalid_count = True
            self.release.fill(False)
            return
        self.counts.append(count)
        if len(self.counts) < 2:
            return
        previous = self.counts[-2]
        if count == previous == 0:
            for values in (self.occupancy, self.departures, self.partial, self.release):
                values.fill(0)
            self.leaving = self.invalid_day = False
            return
        self.peak = max(self.peak, count, previous)
        capacity = max(1, math.ceil(self.peak / max(1, self.nz) - 1e-9))
        if self.occupancy.sum() <= 1e-6 and previous > 0:
            self.occupancy.fill(previous / max(1, self.nz))
        change = previous - self.counts[0] if len(self.counts) == 3 else 0
        if change > 0 and self.leaving:
            self.invalid_day = True
        if change < 0:
            self.leaving = True
            if round(-change) and signal is not None:
                self.credit_departures(round(-change), capacity, signal)
        self.balance_occupancy(count, capacity)
        if count <= 0 or self.invalid_day:
            self.release.fill(count <= 0 and (self.leaving or self.had_people) and not self.invalid_day)
            self.partial.fill(False)
        else:
            self.release |= self.departures >= capacity
            self.partial = (self.departures >= 1) & (self.departures < capacity)

    def reward_rates(self, hour, day):
        return self.rates_at(math.floor(hour) % 24, day, 7.55 / 293.07107)

    def rates_at(self, slot, day, gas_price):
        price = .16 if day is not None and day >= 5 else [.16, .18, .20, .16][
            (slot >= 6) + (slot >= 12) + (slot >= 19)
        ]
        gas_carbon = 53.12 / 293.07107
        cost = 80 * price + 205 * gas_price
        carbon = 80 * self.carbon[slot] + 205 * gas_carbon
        electricity = (.2 * price / cost + .2 * self.carbon[slot] / carbon) / 1000
        gas = (.2 * gas_price / cost + .2 * gas_carbon / carbon) / 1000
        return electricity / gas, (.6 / 5) / gas

    def envelope_load(self, temp):
        return 0.

    def thermal_tie(self):
        return self.tie

    def lead_hours(self, temp, lo, hi, mass, flow):
        cold, hot = np.maximum(lo - temp, 0), np.maximum(temp - hi, 0)
        if max(cold.max(), hot.max()) <= .05:
            return 0.
        air = .55 * self.air * flow
        heat_mid, cool_mid = .5 * (temp + lo), .5 * (temp + hi)
        heat = np.maximum(260, air * np.maximum(306.5 - heat_mid, 4) + self.load + self.envelope_load(heat_mid) + self.tie * (mass - heat_mid))
        cool = np.maximum(260, air * np.maximum(cool_mid - 285.5, 3) - self.load - self.envelope_load(cool_mid) - self.tie * (mass - cool_mid))
        scale = 1 + self.gain * (air + self.thermal_tie())
        heating = np.where(cold > .05, 3.2 + 1.55 * cold / np.maximum(self.gain * heat / scale, .22), 0)
        cooling = np.where(hot > .05, 2.2 + 1.30 * hot / np.maximum(self.gain * cool / scale, .22), 0)
        return np.clip((max(heating.max(), cooling.max()) / 12) * self.lead_scale, .15, 2.90)

    unoccupied_cap = 33000.
    occupied_cap = 32500.

    def comfort_weights(self, hour, now, count, base, climate_multiplier=1.):
        gamma = 1 / (1 + self.gain * self.thermal_tie())
        steps = max(1.2, (self.end - self.schedule_advance - hour) * 12 + self.schedule_advance * 12) if now else 12.
        horizon = np.clip((1 - gamma**min(steps, 13)) / np.maximum(1 - gamma, .0001), 1.05, 2.65)
        base *= len(self.ahus) / max(1, self.nz)
        if not now or count is None or count <= 0:
            return np.clip(base * horizon * climate_multiplier, 27500, self.unoccupied_cap)
        active = ~self.release
        concentration = min(self.nz / max(1, active.sum()), 1.15)
        prices = np.clip(base * concentration * horizon * climate_multiplier, 13500, self.occupied_cap)
        return np.where(active, np.where(self.partial, .9 * prices, prices), 400.)

    def comfort_schedule(self, raw, soon, count, hour, day, wait):
        if not raw and abs(hour - self.start) <= .03:
            return soon is True or (soon is None and (day is None or day <= 4))
        if raw and self.end - .01 <= hour <= self.end + .03:
            return not (soon is False or (count is not None and count <= 0))
        return raw

    def note_arrival(self, count, hour, elapsed, temp):
        if count is None or count <= 0:
            return
        if not self.had_people and elapsed < 4:
            self.arrivals.append(max(self.start, hour))
            self.expected_arrival = np.clip(np.percentile(self.arrivals, 15) - .12, self.start, self.start + 2.5)
        self.had_people = True
        if not self.arrival_checked:
            late = np.maximum(self.low - temp, temp - self.high).max()
            if late > .25 or (self.preconditioned and late < .10):
                self.lead_scale = np.clip(self.lead_scale * (1.20 if late > .25 else .95), .80, 2.25)
            self.arrival_checked, self.preconditioned = True, False

    def targets(self, temp, mass, flow, water, hour, day, count, raw, soon):
        self.prewarm = self.water_min
        wait = self.until_open(hour, day)
        now = self.comfort_schedule(raw, soon, count, hour, day, wait)
        if now and not self.was_open:
            self.arrival_checked = self.had_people = False
        self.was_open = now
        margin = np.clip(.015 + .75 * self.noise, .015, .10)
        remaining = self.end - self.schedule_advance - hour
        if now and 0 < remaining <= .35:
            margin *= max(.30, remaining / .35)
        lo, hi = self.low + margin, self.high - margin
        idle = np.full(self.nz, self.low - 12), np.full(self.nz, self.high + 10), now, False
        if now:
            elapsed = (hour - self.start) % 24
            if abs(hour - self.start) <= .04 or (self.schedule_advance and hour < self.start and wait <= .15):
                elapsed = 0.
            self.note_arrival(count, hour, elapsed, temp)
            if count == 0 and self.had_people and (self.leaving or elapsed >= 4):
                return idle
            if count == 0 and not self.had_people and (raw or not self.schedule_advance):
                delay = self.expected_arrival - self.start
                if elapsed >= max(.67, delay + .50):
                    self.preconditioned = False
                    return idle
                if elapsed >= max(.33, delay + .20):
                    standby_lo, standby_hi = np.full(self.nz, self.low - .8), np.full(self.nz, self.high + .8)
                    needed = (temp < standby_lo).any() or (temp > standby_hi).any()
                    return standby_lo, standby_hi, now, needed
            if not self.invalid_count and self.leaving:
                reduced = np.maximum(.015, .45 * margin)
                lo = np.where(self.release, self.low - 3, np.where(self.partial, self.low + reduced, lo))
                hi = np.where(self.release, self.high + 10, np.where(self.partial, self.high - reduced, hi))
            return lo, hi, now, True
        if soon is False and wait <= .96:
            return idle
        wait += max(0., self.expected_arrival - self.start)
        lead = self.lead_hours(temp, lo, hi, mass, flow)
        if 0 < lead and wait <= lead:
            self.preconditioned = True
            steps = max(1., 12 * wait - 2.5)
            return np.minimum(lo, temp + (lo - temp) / steps), np.maximum(hi, temp - (temp - hi) / steps), now, True
        gaps = np.maximum(lo - temp, 0)
        worst = gaps.max()
        if 0 < lead < self.prewarm_limit and worst > 3.5 and gaps.mean() > 1.6 and wait <= lead + self.prewarm_buffer:
            target = np.clip(324 + 1.8 * worst, 328, 340)
            if water < target - 1 and wait <= lead + min(self.prewarm_buffer, (target - water) / 2.5 / 12):
                self.prewarm = target
        return idle

    def thermal_terms(self, zone):
        tie = self.tie[zone.ids]
        return self.gain[zone.ids], tie, zone.load + tie * zone.mass

    def storage_credit(self, grid, zone, after, chiller, mode, active, back):
        return 0.

    def grid_cost(self, grid, zone, electric, back, mode=0):
        gain, tie, load = self.thermal_terms(zone)
        active = ~self.release[zone.ids] if self.was_open else np.ones(zone.ids.size, dtype=bool)
        lo, hi, temp = zone.lo, zone.hi, zone.temp
        lower = (lo - temp) / gain + tie * lo - load
        upper = (hi - temp) / gain + tie * hi - load
        full, air, supply, heat, after, fan, chiller, pump = self.candidate_physics(
            grid, temp, lo, hi, gain, tie, load, lower, upper, back, zone.outside, zone.water, zone.flow,
            mode, pump_factor=3.0612, active=active
        )
        cost = electric * (fan + chiller + pump) + heat.sum(axis=1) + comfort_loss(after, lo, hi) @ zone.weights
        cost -= self.storage_credit(grid, zone, after, chiller, mode, active, back)
        i = cost.argmin()
        settings = tuple(values[i] for values in grid)
        plan = AirPlan(1, settings, np.clip(air[i] / np.maximum(full[i], 1e-9), .1, 1),
                       air[i], supply[i, 0], heat[i], chiller[i])
        return cost[i], plan, after[i]

    def search(self, zone, electric, back, mode=0, grid=None):
        coarse = self.grid_cost(self.coarse if grid is None else grid, zone, electric, back, mode)
        fine = self.grid_cost(self.fine_grid(coarse[1].settings), zone, electric, back, mode)
        return min((coarse, fine), key=lambda result: result[0])

    def passive(self, zone):
        gain, tie, pull = self.thermal_terms(zone)
        return (zone.temp + gain * pull) / (1 + gain * tie)

    def off(self, zone):
        size = zone.ids.size
        return AirPlan(0, (0., self.sat_max, .7), np.full(size, .1), np.zeros(size), zone.outside, np.zeros(size))

    def flush(self, zone, hour, day, now, soon):
        if now or not 1 <= hour <= 5 or self.until_open(hour, day) > 5.5:
            return None
        if self.cool_ewma < max(6000, 4.5 * self.heat_ewma):
            return None
        mean = min(zone.mass.mean(), zone.temp.mean())
        if mean <= self.high - .5 or not 285.5 <= zone.outside < mean - 6 or zone.temp.min() <= self.low + 1.6:
            return None
        flushing = (zone.temp > self.high - .35) & (zone.mass > self.high - .45) & (zone.temp > zone.outside + 6)
        if flushing.sum() < max(1, zone.ids.size // 2):
            return None
        damper = np.where(flushing, 1., .1)
        full = self.air * zone.flow * math.sqrt(.1)
        return AirPlan(1, (200., 305., 0.), damper, damper * full, zone.outside, np.zeros(zone.ids.size))

    def dispatch_reward(self, zone, electric, hour, day, now, soon, engaged, ahu):
        off = self.off(zone)
        if not engaged:
            return self.flush(zone, hour, day, now, soon) or off
        off_cost = comfort_loss(self.passive(zone), zone.lo, zone.hi) @ zone.weights
        if off_cost <= 0:
            return off
        weights = self.last_flow[zone.ids]
        back = (weights * zone.temp).sum() / max(weights.sum(), 1e-9)
        cost, plan, _ = self.search(zone, electric, back)
        return off if off_cost <= cost else plan

    def boiler_target(self, supply, heat, active, water, outside, now, hour):
        if self.no_heat == 0:
            hours = max(0., self.end - self.schedule_advance - hour) if now else 0.
            stored = (4180 * 1000 * 1.5 / 3.6e6) * max(0., water - 316)
            coast = now and outside.mean() > 266 and 0 < hours <= .55 and stored >= 1.35 * (heat.sum()/1000) * hours
            head, margin, floor = (12., .4, 310.) if coast else (4.5, 1., 314.)
            required = np.clip(np.where(active, supply + heat / (self.coil * math.sqrt(head)) + margin, 310).max(),
                               floor, 350)
            if required >= self.water_target:
                self.water_target = required
            else:
                self.water_target = 310. if coast else .72 * self.water_target + .28 * required
        elif self.prewarm > 310:
            self.water_target = self.prewarm
        else:
            self.water_target = max(310., .84 * self.water_target + .16 * 310) if self.no_heat < 5 and now else 310.
        return self.water_target

    def air_actions(self, temp, lo, hi, load, mass, outside, water, flow,
                    weights, electric, hour, day, now, soon, engaged):
        continuous, discrete = self.action_buffers()
        air, supply, heat = np.zeros(self.nz), np.full(self.nz, 290.), np.zeros(self.nz)
        chiller = 0.
        for i, g in enumerate(self.groups):
            if not g.size:
                continue
            zone = ZoneGroup(g, temp[g], lo[g], hi[g], load[g], mass[g], outside[i], water, flow[g], weights[g])
            plan = self.dispatch_reward(zone, electric, hour, day, now, soon, engaged, i)
            discrete[i], air[g], supply[g], heat[g] = plan.running, plan.air, plan.supply, plan.heat
            chiller += plan.chiller
            self.write_ahu(continuous, i, plan.settings, g, plan.damper)
        return continuous, discrete, air, supply, heat, chiller

    def update_regime(self, chiller, delivered):
        self.cool_ewma = .992 * self.cool_ewma + .008 * (chiller * 3.5)
        self.heat_ewma = .992 * self.heat_ewma + .008 * delivered.sum()

    def decide(self, obs):
        reading, signal, outside, water, flow = self.thermal_readings(obs)
        hour, day = self.clock(obs, self.step)
        count = self.occupant_count(obs)
        self.track_people(count, signal)
        raw = self.start <= hour < self.end if self.mode_sensor is None else bool(obs[self.mode_sensor] > .5)
        soon = None if self.soon_sensor is None else bool(obs[self.soon_sensor] > .5)
        temp, mass = self.forecast(reading)
        lo, hi, now, engaged = self.targets(temp, mass, flow, water, hour, day, count, raw, soon)
        electric, base = self.reward_rates(hour, day)
        weights = self.comfort_weights(hour, now, count, base)
        load = self.load_for(raw)
        continuous, discrete, air, supply, heat, chiller = self.air_actions(
            temp, lo, hi, load, mass, outside, water, flow, weights, electric, hour, day, now, soon, engaged
        )
        active, _, delivered = self.pump_output(air, supply, heat, water, continuous, discrete)
        if now:
            self.update_regime(chiller, delivered)
        if self.water_slots:
            target = self.boiler_target(supply, heat, active, water, outside, now, hour)
            continuous[self.water_slots[0]] = self.encode("supply_water_temperature_setpoint", target, 310, 350)
        self.save_step(air, supply, delivered, raw, mass)
        return self.action(continuous, discrete)


Controller = RewardController
