"""v05 ước lượng truyền nhiệt qua vỏ, tối ưu bơm chung và làm mát sớm (tham chiếu v04_2)."""

import math

import numpy as np

from versions._thermal import mesh
from versions.v02 import ZoneGroup, comfort_loss
from versions.v03 import SeparatedController


class EnvelopeController(SeparatedController):
    """Cấu hình nộp v04_2 dùng bộ giải occupancy theo độ lệch nhiệt của v02."""

    schedule_advance = 1 / 12
    prewarm_limit, prewarm_buffer = 1.35, .30
    unoccupied_cap = occupied_cap = 34500.
    flush_start, flush_wait_max, flush_out_min, flush_floor = 1.25, 4.8, 283., 1.25

    def __init__(self, building_meta_data, action_spec):
        super().__init__(building_meta_data, action_spec)
        self.nominal_band = self.low, self.high
        self.zone_ahu = np.zeros(self.nz, dtype=int)
        for i, group in enumerate(self.groups):
            self.zone_ahu[group] = i
        self.band_sensors = [
            np.array([self.col.get(f"{zone}_zone_air_{side}_temperature_setpoint_sensor", -1)
                      for zone in self.zones], dtype=int)
            for side in ("heating", "cooling")
        ]
        first = self.ahus[0] if self.ahus else ""
        sat = self.action_scale.get(f"{first}_supply_air_temperature_setpoint", {})
        self.sat_min, self.sat_max = sat.get("min_native_value", 285.), sat.get("max_native_value", 305.)
        self.pst_max = self.action_scale.get(f"{first}_supply_air_static_pressure_setpoint", {}).get("max_native_value", 2000.)
        self.dp_max = self.action_scale.get("differential_pressure_setpoint", {}).get("max_native_value", 20.)
        water = self.action_scale.get("supply_water_temperature_setpoint", {})
        self.water_min, self.water_max = water.get("min_native_value", 310.), water.get("max_native_value", 350.)
        self.water_target = self.water_min
        self.heat_pressures = np.clip(np.unique(self.coarse[0]), 200, self.pst_max)
        self.coarse = (
            np.clip(self.coarse[0], 200, self.pst_max),
            np.clip(self.coarse[1], self.sat_min, self.sat_max),
            self.coarse[2],
        )
        self.ua = np.zeros(self.nz)
        self.ambient = self.raw_people = self.people_scale = None
        self.precool_shift = self.precool_bonus = 0.

    def occupant_count(self, obs):
        if self.people_sensor is None or not np.isfinite(obs[self.people_sensor]):
            return None
        raw = float(obs[self.people_sensor])
        if self.people_scale is None:
            fractional = abs(raw - round(raw)) > .001
            if raw < -.0001 or fractional:
                count_125 = raw * 126 + 125
                if abs(count_125 - round(count_125)) < .01 and (raw >= -.0001 or count_125 >= -.05):
                    self.people_scale = 125.
                else:
                    proposed = 0
                    if -.9995 < raw < -.50:
                        proposed = round(-raw / max(1 + raw, 1e-6))
                    elif raw >= -.0001 and self.raw_people is not None:
                        change = abs(raw - self.raw_people)
                        if .0001 < change < .25:
                            proposed = round(1 / change) - 1
                    decoded = raw * (proposed + 1) + proposed
                    if proposed >= 10 and abs(decoded - round(decoded)) < .01:
                        self.people_scale = float(proposed)
            elif raw >= 2.99 and abs(raw - round(raw)) <= .0001:
                self.people_scale = 0.
        self.raw_people = raw
        if self.people_scale:
            return float(max(0, round(raw * (self.people_scale + 1) + self.people_scale)))
        if abs(raw - round(raw)) <= .0001 and raw >= -.0001:
            return float(max(0, round(raw)))
        return max(0., raw)

    def comfort_band(self, obs, raw):
        heating, cooling = self.band_sensors
        if raw and self.step > 0 and (heating >= 0).all() and (cooling >= 0).all():
            lo, hi = np.median(obs[heating]), np.median(obs[cooling])
            if 285 < lo < hi < 310 and hi - lo <= 6.5:
                return lo, hi
        return self.nominal_band

    def reward_rates(self, hour, day):
        slot = math.floor((hour + 1 / 12) % 24 + 1e-6) % 24
        gas_price = 8.75 - (8.75 - 6.80) * np.clip((self.ambient - 270) / 26, 0, 1)
        return self.rates_at(slot, day, gas_price / 293.07107)

    def thermal_tie(self):
        return self.tie + self.ua

    def envelope_load(self, temp):
        return self.ua * (self.outside_by_zone - temp)

    def thermal_terms(self, zone):
        group = zone.ids
        ua, tie = self.ua[group], self.tie[group]
        return self.gain[group], tie + ua, zone.load + tie * zone.mass + ua * zone.outside

    def predict(self, temp, record, load):
        air, supply, heat, _, mass, outside = record
        return (temp + self.gain * (heat + air * supply + self.tie * mass + self.ua * outside + load)) / (
            1 + self.gain * (air + self.tie + self.ua)
        )

    def update_envelope(self, reading, count):
        self.mass = reading.copy() if self.mass is None else self.mass + .022 * (reading - self.mass)
        previous, self.reading = self.reading, reading
        if len(self.history) < 2:
            return None
        record = self.history[-2]
        air, supply, heat, mode, mass, outside = record
        load = self.load_for(mode)
        predicted = self.predict(previous, record, load)
        error = np.clip(reading - predicted, -3, 3)
        denominator = 1 + self.gain * (air + self.tie + self.ua)
        sensitivity = 1 / ((1 + self.gain * (air + self.tie)) / self.gain)
        correction = error * (denominator / self.gain)
        self.noise = .94 * self.noise + .06 * np.minimum(abs(error), 1)
        mode_changed = len(self.history) >= 3 and self.history[-3][3] != mode
        delta_out = outside - predicted
        if mode_changed:
            self.mode_heat = np.clip(self.mode_heat + .5 * (1 if mode else -1) * correction, 0, 40 * self.area)
        else:
            old_ua = self.ua
            if count == 0 and not mode and (abs(delta_out) >= 10).any():
                change = np.where(abs(delta_out) >= 10, .015 * correction * delta_out / (delta_out**2 + 16**2), 0)
                self.ua = np.clip(self.ua + change, 0, .45 * self.area)
            elif (self.ua > 0).any() and (delta_out > -6).any():
                self.ua = np.where(delta_out > -6, .985 * self.ua, self.ua)
            self.load = self.load + .5 * correction - (self.ua - old_ua) * delta_out
        drive = heat + air * (supply - predicted) + self.tie * (mass - predicted) + self.ua * delta_out + load
        drift = .04 * error * denominator * drive / (drive**2 + 400**2)
        self.gain = np.clip(self.gain + drift, .35 * self.initial_gain, 3. * self.initial_gain)
        return error, sensitivity, mode_changed

    def plan_precool(self, temp, hour, day, now, engaged, electric):
        self.precool_shift = self.precool_bonus = 0.
        outside = self.outside_mean
        if (now and engaged and (day is None or day < 5) and 6 <= hour < 11.5
                and self.cool_ewma >= max(1400, 28 * self.nz, 3.5 * self.heat_ewma)
                and temp.min() > self.low + 1.05 and temp.mean() > self.high - .55
                and 285.5 <= outside <= self.high - 4.5):
            self.precool_shift = np.clip(self.high - max(self.low + 1., outside + 2.4), .25, 1.15)
            self.precool_bonus = .32 * (electric / 3.5) * (3620 * 1.15 / 300)

    def cooling_flow(self, p, mixed, supply, lo, hi, temp, required_hi, gain, tie, load, minimum, full, active):
        if self.precool_shift > .05:
            economizer = (p <= 250) & (np.maximum(mixed - supply[:, 0], 0) <= .0001)
            hi = np.where(economizer[:, None] & active, np.maximum(lo + .65, hi - self.precool_shift), hi)
            required_hi = (hi - temp) / gain + tie * hi - load
        cool = minimum * (supply - hi) > required_hi
        air = np.where(supply < hi - .08, np.clip(-required_hi / np.maximum(hi - supply, .08), minimum, full), minimum)
        return cool, air

    def storage_credit(self, grid, zone, after, chiller, mode, active, back):
        if mode == 1 or self.precool_shift <= .05 or self.precool_bonus <= 0:
            return 0.
        pressure, sat, recirc = grid
        mixed = recirc * back + (1 - recirc) * zone.outside
        miss = np.maximum(zone.lo - after, 0) + np.maximum(after - zone.hi, 0)
        economizer = (pressure <= 250) & (np.maximum(mixed - sat, 0) <= .0001) & (miss.max(axis=1) <= .01)
        return np.where(economizer, self.cooling_value(zone, after, active), 0.)

    def cooling_value(self, zone, temp, active):
        floor = np.maximum(zone.lo + .65, zone.hi - self.precool_shift)
        stored = np.clip(zone.hi - np.maximum(temp, floor), 0, self.precool_shift)
        return stored @ np.where(active, self.area[zone.ids] * self.precool_bonus, 0.)

    def search(self, zone, electric, back, mode=0, grid=None):
        if mode == 1:
            ratios = [.7, 0.] if zone.outside > back + .2 else [.7]
            grid = mesh(self.heat_pressures, [self.sat_max], ratios)
        original = self.grid_cost(self.coarse if grid is None else grid, zone, electric, back, mode)
        settings = original[1].settings
        fine = self.fine_grid(settings)
        if mode == 1:
            fine = mesh(np.unique(fine[0]), [settings[1]], [settings[2]])
        refined = self.grid_cost(fine, zone, electric, back, mode)
        return min((original, refined), key=lambda choice: choice[0])

    @staticmethod
    def flush_horizon(wait):
        return min(8., max(1., (wait - 1 / 12) * 12))

    def dispatch_reward(self, zone, electric, hour, day, now, soon, engaged, ahu):
        off = self.off(zone)
        if not engaged:
            return self.flush(zone, hour, day, now, soon) or off
        drift = self.passive(zone)
        active = ~self.release[zone.ids] if now else np.ones(zone.ids.size, dtype=bool)
        heating, cooling = self.passive_costs(zone, drift)
        off_cost = heating + cooling
        precool = (self.precool_shift > .05 and self.precool_bonus > 0 and active.any()
                   and zone.outside <= self.high - 5 and drift[active].mean() >= self.high - .45)
        if precool:
            off_cost -= self.cooling_value(zone, drift, active)
        elif off_cost <= 0:
            return off
        mode = 0
        if now and active.any():
            current = drift[active]
            two_sided = (self.low - current).max() > .04 and (current - self.high).max() > .04
            mild = 286 <= zone.outside <= self.high - 2.2 and current.max() >= self.high - .45 and heating > 0
            if precool and heating <= 0:
                mode = -1
            elif not (two_sided or mild):
                mode = 1 if heating >= cooling else -1
        flow = self.last_flow[zone.ids]
        back = (flow * zone.temp).sum() / max(flow.sum(), 1e-9)
        cost, plan, after = self.search(zone, electric, back, mode)
        if mode:
            opposite = after[active] - self.high if mode == 1 else self.low - after[active]
            if opposite.max() > .04:
                mode = 0
                cost, plan, after = self.search(zone, electric, back)
        if off_cost <= cost:
            if not now or not active.any():
                return off
            off_violation = np.maximum(self.low - drift[active], drift[active] - self.high).max()
            on_violation = np.maximum(self.low - after[active], after[active] - self.high).max()
            if not (off_violation > .22 and on_violation < off_violation - .08 and cost < 1.35 * max(off_cost, 1)):
                return off
        if now and mode == 1 and plan.chiller <= 1:
            return self.floor_reheat(zone, plan, active, drift, back, max(0., self.end - 1 / 12 - hour))
        return plan

    def shared_pump(self, zone, air, supply, demand, active, electric):
        pressure = np.clip(demand.max()**2 * 1.01, 0., self.dp_max)
        if self.outside_mean < 265 or pressure <= 4.8 or active.sum() <= 1:
            return pressure
        candidates = np.unique(np.r_[np.linspace(min(2.5, .35 * pressure), pressure, 11), min(4.5, pressure), pressure])
        heads = np.sqrt(np.maximum(candidates, 1e-6))[:, None]
        valves = np.where(active, np.clip(demand / heads, 0, 1), 0.)
        pump = 3.0612 * candidates**1.5 * valves.sum(axis=1)
        delivered = np.minimum(self.coil * heads * valves * np.maximum(zone.water - supply, 0),
                               air * np.maximum(308.15 - supply, 0))
        load = zone.load + self.tie * zone.mass + self.ua * self.outside_by_zone
        after = (zone.temp + self.gain * (delivered + (air * supply + load))) / (
            1 + self.gain * (air + self.thermal_tie())
        )
        costs = electric * pump + delivered.sum(axis=1) + comfort_loss(after, zone.lo, zone.hi) @ zone.weights
        return candidates[costs.argmin()]

    def coordinated_boiler(self, supply, heat, active, delivered, water, now, hour):
        if not self.no_heat:
            remaining = max(0., self.end - 1 / 12 - hour) if now else 0.
            cold = self.outside_mean < 265
            pad, safety, window, floor = (1.6, 1.40, .45, 316.) if cold else (.7, 1.18, .65, 314.)
            coast = np.where(active, supply + heat / (self.coil * math.sqrt(12)) + pad, self.water_min).max()
            coast = np.clip(coast, floor, self.water_max - 2)
            stored = (4180 * 1000 * 1.5 / 3.6e6) * max(0., water - coast)
            kw = delivered.sum() / 1000
            if now and 0 < remaining <= window and kw > .1 and stored >= safety * kw * remaining:
                self.water_target = self.water_min
            else:
                required = np.where(active, supply + heat / (self.coil * math.sqrt(4.5)) + 1, self.water_min).max()
                required = np.clip(required, 314, self.water_max)
                self.water_target = max(required, .72 * self.water_target + .28 * required)
        elif self.prewarm > self.water_min:
            self.water_target = self.prewarm
        elif self.no_heat < 5 and now:
            self.water_target = max(self.water_min, .84 * self.water_target + .16 * self.water_min)
        else:
            self.water_target = self.water_min
        return self.water_target

    def decide(self, obs):
        reading, outside, water, flow = self.read_sensors(obs)
        self.outside_mean = outside.mean() if outside.size else 290.
        self.outside_by_zone = outside[self.zone_ahu]
        self.ambient = self.outside_mean if self.ambient is None else .9965 * self.ambient + .0035 * self.outside_mean
        count = self.occupant_count(obs)
        signal = self.update_envelope(reading, count)
        self.track_people(self.occupant_count(obs), signal)
        if count is not None and count > 0:
            self.partial &= ~self.release
        hour, day = self.clock(obs, self.step)
        raw = self.start <= hour < self.end if self.mode_sensor is None else bool(obs[self.mode_sensor] > .5)
        soon = None if self.soon_sensor is None else bool(obs[self.soon_sensor] > .5)
        self.low, self.high = self.comfort_band(obs, raw)
        temp, mass = self.forecast(reading)
        lo, hi, now, engaged = self.targets(temp, mass, flow, water, hour, day, count, raw, soon)
        electric, base = self.reward_rates(hour, day)
        self.plan_precool(temp, hour, day, now, engaged, electric)
        weights = self.comfort_weights(hour, now, count, base, 1.12 if self.outside_mean < 255 else 1.)
        load = self.load_for(raw)
        continuous, discrete, air, supply, heat, chiller = self.air_actions(
            temp, lo, hi, load, mass, outside, water, flow, weights, electric, hour, day, now, soon, engaged
        )
        active = heat > 10
        demand = np.where(active, heat / (self.coil * np.maximum(water - supply, 1)), 0)
        hydraulic = ZoneGroup(np.arange(self.nz), temp, lo, hi, load, mass, self.outside_mean, water, flow, weights)
        pressure = self.shared_pump(hydraulic, air, supply, demand, active, electric) if active.any() else 0.
        delivered = self.write_pump(air, supply, water, demand, pressure, continuous, discrete)
        if now:
            self.update_regime(chiller, delivered)
        if self.water_slots:
            target = self.coordinated_boiler(supply, heat, active, delivered, water, now, hour)
            continuous[self.water_slots[0]] = self.encode("supply_water_temperature_setpoint", target,
                                                          self.water_min, self.water_max)
        self.history.append((air, supply, delivered, raw, mass, self.outside_by_zone))
        if (air > 0).any():
            self.last_flow = np.where(air > 0, air / self.air, .001)
        return self.action(continuous, discrete)


Controller = EnvelopeController
