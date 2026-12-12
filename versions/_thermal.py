"""Mô hình nhiệt và lưới tìm kiếm dùng chung bởi các phiên bản v02–v05."""

from collections import deque
import math
import re

import numpy as np
from scipy.ndimage import label


def natural_order(name):
    return tuple(int(part) if part.isdigit() else part for part in re.split(r"(\d+)", str(name)))


def mesh(*axes):
    return tuple(axis.ravel() for axis in np.meshgrid(*axes, indexing="ij"))


class HVACInputs:
    """Ánh xạ sensor và actuator theo metadata của từng tòa nhà."""

    def __init__(self, meta):
        self.col = {str(name): index for index, name in enumerate(meta["observation_field_names"])}
        self.observation_scale = meta.get("observation_normalization_metadata") or {}
        self.action_scale = meta.get("action_normalization_metadata") or {}
        self.zones = sorted(meta["zone_action_indices"], key=natural_order)
        self.nz = len(self.zones)
        assignments = meta.get("ahu_zone_assignments") or meta.get("aha_zone_assignments") or {}
        self.ahus = sorted(assignments, key=natural_order)
        zone_index = {zone: i for i, zone in enumerate(self.zones)}
        self.groups = [
            np.array([zone_index[z] for room in assignments[ahu]
                      if (z := str(room).replace("room_", "VAV_")) in zone_index], dtype=int)
            for ahu in self.ahus
        ]
        self.sat = list(meta["temp_indices"])
        self.pressure = list(meta["pressure_indices"])
        self.recirc = list(meta["recirculation_indices"])
        self.water_slots = list(meta["water_indices"])
        self.dampers, self.valves = (
            np.array([meta["zone_action_indices"][z][key] for z in self.zones], dtype=int)
            for key in ("supply_air_damper_percentage_command", "reheat_valve_percentage_command")
        )
        self.zone_sensor = np.array([self.col.get(f"{z}_zone_air_temperature_sensor", -1)
                                     for z in self.zones], dtype=int)
        self.flow_sensor = np.array([self.col.get(f"{z}_supply_air_flowrate_setpoint", -1)
                                     for z in self.zones], dtype=int)
        self.water_sensor = self.sensor("hws_supply_water_temperature_sensor", "supply_water_temperature_sensor")
        self.mode_sensor = self.col.get("comfort_mode_now")
        self.people_sensor = self.col.get("num_occupants")
        self.start = float(meta.get("morning_start_hour", 6))
        self.end = float(meta.get("evening_start_hour", 19))
        self.low, self.high = map(float, meta["comfort_temp_window"])
        self.n_continuous = int(meta["n_continuous_action"])
        self.n_discrete = int(meta["n_discrete_action"])

    def sensor(self, exact, suffix):
        return self.col[exact] if exact in self.col else next(
            (i for name, i in self.col.items() if name.endswith(suffix)), None
        )

    def scales(self, name, mean, variance):
        stats = self.observation_scale.get(name, {})
        return stats.get("sample_mean", mean), stats.get("sample_std", math.sqrt(stats.get("sample_variance", variance)))

    def encode(self, name, native, low, high):
        scale = self.action_scale.get(name, {})
        lo = scale.get("min_native_value", low)
        hi = scale.get("max_native_value", high)
        bottom = scale.get("min_normalized_value", -1.0)
        top = scale.get("max_normalized_value", 1.0)
        return bottom + (np.clip(native, lo, hi) - lo) * (top - bottom) / max(hi - lo, 1e-9)

    def clock(self, obs, elapsed):
        def phase(which, default):
            sine, cosine = (self.col.get(f"{which}_{axis}_000") for axis in ("sin", "cos"))
            return default if sine is None or cosine is None else math.atan2(obs[sine], obs[cosine]) % math.tau

        hour, day = phase("hod", None), phase("dow", None)
        return ((self.start + elapsed / 12) % 24 if hour is None else hour * 12 / math.pi,
                None if day is None else round(day * 7 / math.tau) % 7)

    def until_open(self, hour, day):
        if day is None:
            return (self.start - hour) % 24
        if day < 5 and hour < self.start:
            return self.start - hour
        return 24 - hour + self.start if (day + 1) % 7 < 5 else 99.0

    def action_buffers(self):
        return np.full(self.n_continuous, -1, dtype=np.float32), np.zeros(self.n_discrete, dtype=np.int32)

    @staticmethod
    def action(continuous, discrete):
        return {"continuous_action": np.clip(np.nan_to_num(continuous, nan=-1), -1, 1),
                "discrete_action": discrete}


class ThermalController(HVACInputs):
    sat_min, sat_max, pst_max, dp_max = 285., 305., 2000., 20.
    noise_rate = .05
    initial_noise = .03
    air = 1.2 * 1006
    coil = 4180 * 1000 * 0.108 / 3600
    coarse = mesh(
        [200, 250, 320, 420, 560, 750, 1000, 1350, 1700, 2000],
        [285, 286.5, 288, 289.5, 291, 293, 295, 297, 299.5, 302, 305],
        [.7, .6, .5, .4, .3, .2, .1, 0],
    )

    def __init__(self, building_meta_data, action_spec):
        super().__init__(building_meta_data)
        self.outside_sensors = [self.sensor(f"ahs_{ahu}_outside_air_temperature_sensor",
                                            "outside_air_temperature_sensor") for ahu in self.ahus]
        grid = building_meta_data.get("zone_map")
        self.area = np.full(self.nz, 120.0)
        if grid is not None and np.ndim(grid) == 2 and np.size(grid) <= 6_000_000:
            labels, count = label(np.asarray(grid) == 0)
            if count == self.nz:
                areas = np.maximum(4, np.bincount(labels.ravel())[1:] * .04)
                for i, zone in enumerate(self.zones):
                    suffix = re.search(r"(\d+)$", zone)
                    j = int(suffix[1]) - 1 if suffix else i
                    if 0 <= j < count:
                        self.area[i] = areas[j]

        self.initial_gain = 300 / (3620 * self.area)
        self.gain = self.initial_gain.copy()
        self.tie = 8 * self.area
        self.load = np.zeros(self.nz)
        self.mode_heat = 8 * self.area
        self.noise = np.full(self.nz, self.initial_noise)
        self.mass = self.reading = None
        self.history = deque(maxlen=4)
        self.last_flow = np.full(self.nz, .1)
        self.step, self.no_heat, self.water_target = 0, 10**6, 310.

    def temperature(self, values, key, fallback, mean, variance=1):
        offset, scale = self.scales(key, mean, variance)
        sensible = lambda value: (value > 150) & (value < 450)
        kelvin = np.where(sensible(values), values, values * scale + offset)
        return np.where(sensible(kelvin), kelvin, fallback)

    def load_for(self, mode):
        return self.load + (self.mode_heat if mode else 0.)

    def predict(self, temp, record, load):
        air, supply, heat, _, mass = record
        return (temp + self.gain * (heat + air * supply + self.tie * mass + load)) / (
            1 + self.gain * (air + self.tie)
        )

    def update_heat_balance(self, reading):
        self.mass = reading.copy() if self.mass is None else self.mass + .022 * (reading - self.mass)
        signal = None
        if len(self.history) >= 2:
            record = self.history[-2]
            air, supply, heat, mode, mass = record
            load = self.load_for(mode)
            predicted = self.predict(self.reading, record, load)
            error = np.clip(reading - predicted, -3, 3)
            stiffness = (1 + self.gain * (air + self.tie)) / self.gain
            changed = len(self.history) >= 3 and self.history[-3][3] != mode
            self.noise = (1 - self.noise_rate) * self.noise + self.noise_rate * np.minimum(abs(error), 1)
            if changed:
                sign = 1 if mode else -1
                self.mode_heat = np.clip(self.mode_heat + .5 * sign * error * stiffness, 0, 40 * self.area)
            else:
                self.load += .5 * error * stiffness
            drive = heat + air * (supply - predicted) + self.tie * (mass - predicted) + load
            drift = .04 * error * (1 + self.gain * (air + self.tie)) * drive / (drive**2 + 400**2)
            self.gain = np.clip(self.gain + drift, .35 * self.initial_gain, 3 * self.initial_gain)
            signal = error, 1 / stiffness, changed
        self.reading = reading
        return signal

    def fine_grid(self, settings):
        p, sat, r = settings
        return mesh(
            np.unique(np.clip(p * np.array([.75, .88, 1., 1.12, 1.25]), 200, self.pst_max)),
            np.unique(np.clip(sat + np.array([-1.2, -.5, 0, .5, 1.2]), self.sat_min, self.sat_max)),
            np.unique(np.clip(r + np.array([-.08, -.04, 0, .04, .08]), 0, .7)),
        )

    def candidate_physics(self, grid, temp, lo, hi, gain, tie, load, required_lo, required_hi,
                          back, out, water, flow, mode=0, pump_factor=4., active=None):
        p, sat, recirc = grid
        mixed = recirc * back + (1 - recirc) * out
        supply = (mixed if mode == 1 else np.minimum(sat, mixed))[:, None]
        full = self.air * flow * np.sqrt(p[:, None] / 2000)
        minimum = .1 * full
        hot = min(308.15, water)
        capacity = self.coil * math.sqrt(self.dp_max) * np.maximum(water - supply, 0)
        heat_air = np.clip(required_lo / np.maximum(hot - lo, .5), minimum,
                           np.minimum(full, np.maximum(minimum, capacity / np.maximum(hot - supply, .5))))
        warm = np.clip(required_lo / np.maximum(supply - lo, .5), minimum, full)
        heat_air = np.where(supply > lo + .5, warm, heat_air)
        needs_heat = (mode != -1) & (minimum * (supply - lo) < required_lo)
        heat = np.where(needs_heat, np.clip(required_lo + heat_air * (lo-supply), 0,
                                           np.minimum(heat_air * np.maximum(hot-supply, 0), capacity)), 0)
        cooling, cool_air = self.cooling_flow(p, mixed, supply, lo, hi, temp, required_hi,
                                              gain, tie, load, minimum, full, active)
        air = np.where(needs_heat, heat_air, np.where((mode != 1) & cooling, cool_air, minimum))
        after = (temp + gain * (heat + air * supply + load)) / (1 + gain * (air + tie))
        air_total = air.sum(axis=1)
        fan = air_total / self.air * np.maximum(p, 200) / .90 * (2 - recirc)
        chiller = air_total * np.maximum(mixed - supply[:, 0], 0) / 3.5
        valve_flow = heat / (self.coil * np.maximum(water - supply, 1))
        pump = pump_factor * np.clip(valve_flow.max(axis=1)**2, 0, self.dp_max) * valve_flow.sum(axis=1)
        return full, air, supply, heat, after, fan, chiller, pump

    def cooling_flow(self, p, mixed, supply, lo, hi, temp, required_hi, gain, tie, load, minimum, full, active):
        needs_cooling = minimum * (supply - hi) > required_hi
        control = np.where(supply < hi - .3, np.clip(-required_hi / np.maximum(hi - supply, .3), minimum, full),
                           np.where(supply < temp, full, minimum))
        return needs_cooling, control

    def read_sensors(self, obs, water_default=330.):
        raw = obs[self.zone_sensor]
        reading = self.temperature(raw, "zone_air_temperature_sensor",
                                   295 if self.reading is None else self.reading, 295, 25)
        outside = np.array([self.temperature(obs[i], "outside_air_temperature_sensor", 290, 290)
                            if i is not None else 290 for i in self.outside_sensors])
        water = (float(self.temperature(obs[self.water_sensor], "supply_water_temperature_sensor",
                                        water_default, water_default))
                 if self.water_sensor is not None else water_default)
        raw_flow = obs[self.flow_sensor]
        flow = np.where((self.flow_sensor >= 0) & (raw_flow > .01) & (raw_flow < 100), raw_flow, 2.)
        return reading, outside, water, flow

    def thermal_readings(self, obs):
        reading, outside, water, flow = self.read_sensors(obs)
        return reading, self.update_heat_balance(reading), outside, water, flow

    def forecast(self, reading):
        temp = reading
        if self.history:
            record = self.history[-1]
            temp = np.clip(self.predict(reading, record, self.load_for(record[3])), reading - 6, reading + 6)
        return temp, self.mass + .022 * (temp - self.mass)

    def write_ahu(self, continuous, i, settings, group, damper):
        ahu = self.ahus[i]
        pressure, sat, recirc = settings
        continuous[self.sat[i]] = self.encode(f"{ahu}_supply_air_temperature_setpoint", sat, self.sat_min, self.sat_max)
        continuous[self.pressure[i]] = self.encode(f"{ahu}_supply_air_static_pressure_setpoint", pressure, 0, self.pst_max)
        continuous[self.recirc[i]] = self.encode(f"{ahu}_recirculation_percentage_command", recirc, 0, 1)
        continuous[self.dampers[group]] = self.encode("supply_air_damper_percentage_command", damper, 0, 1)

    def pump_output(self, air, supply, heat, water, continuous, discrete):
        active = heat > 10
        demand = np.where(active, heat / (self.coil * np.maximum(water - supply, 1)), 0)
        pressure = np.clip(demand.max()**2 * 1.01, 0, 20) if active.any() else 0.
        return active, pressure, self.write_pump(air, supply, water, demand, pressure, continuous, discrete)

    def write_pump(self, air, supply, water, demand, pressure, continuous, discrete):
        head = math.sqrt(pressure)
        valve = np.clip(demand / head, 0, 1) if head else np.zeros(self.nz)
        discrete[-1] = pressure > 0
        self.no_heat = 0 if pressure else self.no_heat + 1
        continuous[self.valves] = self.encode("reheat_valve_percentage_command", valve, 0, 1)
        if len(self.pressure) > len(self.ahus):
            continuous[self.pressure[-1]] = self.encode("differential_pressure_setpoint", pressure, 0, self.dp_max)
        delivered = np.minimum(self.coil * head * valve * np.maximum(water - supply, 0),
                               air * np.maximum(308.15 - supply, 0))
        return delivered

    def save_step(self, air, supply, delivered, mode, mass):
        self.history.append((air, supply, delivered, mode, mass))
        if (air > 0).any():
            self.last_flow = np.where(air > 0, air / self.air, .001)

    def get_action(self, obs):
        action = self.decide(np.asarray(obs, dtype=float).reshape(-1))
        self.step += 1
        return action
