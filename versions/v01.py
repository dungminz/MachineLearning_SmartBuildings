"""v01 dự báo xu hướng nhiệt theo zone và điều chỉnh thiết bị theo nhu cầu."""

import re

import numpy as np


class TrendResetController:
    """Short-horizon zone feedback with a shared fan and hot-water reset."""

    _forecast_steps = 4
    _trend_weight = 0.19
    _forecast_limit = 0.42
    _start_request = 0.085
    _stop_request = 0.025

    def __init__(self, building_meta_data, action_spec):
        meta = building_meta_data
        fields = {str(name): i for i, name in enumerate(meta["observation_field_names"])}
        self.observation_size = len(meta["observation_field_names"])
        self.observation_scale = meta.get("observation_normalization_metadata") or {}
        self.action_scale = meta.get("action_normalization_metadata") or {}
        self.comfort = tuple(meta["comfort_temp_window"])
        self.eco = tuple(meta.get("eco_temp_window", (self.comfort[0] - 4, self.comfort[1] + 3)))
        self.now_index = fields.get("comfort_mode_now", -1)
        self.soon_index = fields.get("comfort_mode_soon", -1)
        self.n_continuous = meta["n_continuous_action"]
        self.n_discrete = meta["n_discrete_action"]

        zones = meta["zone_action_indices"]
        zone_index = {name: i for i, name in enumerate(zones)}
        self.damper_slots = [slots["supply_air_damper_percentage_command"] for slots in zones.values()]
        self.valve_slots = [slots["reheat_valve_percentage_command"] for slots in zones.values()]
        self.zone_temperature_indices = [fields.get(f"{zone}_zone_air_temperature_sensor", -1) for zone in zones]
        self.zone_low_indices = [fields.get(f"{zone}_zone_air_heating_temperature_setpoint_sensor", -1) for zone in zones]
        self.zone_high_indices = [fields.get(f"{zone}_zone_air_cooling_temperature_setpoint_sensor", -1) for zone in zones]
        self.water_index = fields.get("hws_supply_water_temperature_sensor", -1)

        assignments = meta.get("ahu_zone_assignments") or meta.get("aha_zone_assignments") or {}
        self.ahus = sorted(assignments, key=self._ahu_order)
        self.groups = [
            np.array([zone_index[zone] for room in assignments[ahu]
                      if (zone := str(room).replace("room_", "VAV_", 1)) in zone_index], dtype=int)
            for ahu in self.ahus
        ]
        shared_outside = next((index for field, index in fields.items()
                               if field.endswith("_outside_air_temperature_sensor")), -1)
        self.outside_indices = [
            fields.get(f"ahs_{ahu}_outside_air_temperature_sensor", shared_outside)
            for ahu in self.ahus
        ]
        self.ahu_slots = list(zip(meta["temp_indices"], meta["pressure_indices"],
                                  meta["recirculation_indices"], strict=False))[:len(self.ahus)]
        self.water_slots = list(meta["water_indices"])
        pressure_slots = meta["pressure_indices"]
        self.pump_slot = pressure_slots[-1] if len(pressure_slots) > len(self.ahus) else None
        if len(self.ahu_slots) != len(self.ahus):
            raise ValueError("Action metadata does not specify all air handlers")

        self.last_temperature = np.empty(0)
        self.trend = np.zeros(len(zones))
        self.running = np.zeros(len(self.ahus), dtype=bool)

    @staticmethod
    def _ahu_order(name):
        return tuple(int(part) if part.isdigit() else part for part in re.split(r"(\d+)", str(name)))

    def _kelvin(self, values, key, fallback):
        stats = self.observation_scale.get(key, {})
        native = (values > 180) & (values < 420)
        if stats:
            sigma = stats.get("sample_std")
            if sigma is None:
                sigma = np.sqrt(stats.get("sample_variance", 1.0))
            values = np.where(native, values, stats["sample_mean"] + sigma * values)
        return np.where((values > 180) & (values < 420), values, fallback)

    def _encode(self, name, value, bounds):
        scale = self.action_scale.get(name, {})
        low = scale.get("min_native_value", bounds[0])
        high = scale.get("max_native_value", bounds[1])
        fraction = (np.clip(value, low, high) - low) / (high - low)
        lo = scale.get("min_normalized_value", -1.0)
        hi = scale.get("max_normalized_value", 1.0)
        return lo + (hi - lo) * fraction

    def _requests(self, obs, temperature, occupied, upcoming):
        preparing = upcoming and not occupied
        default_low, default_high = self.comfort if occupied else self.eco
        low = self._kelvin(obs[self.zone_low_indices], "zone_air_heating_temperature_setpoint_sensor", default_low)
        high = self._kelvin(obs[self.zone_high_indices], "zone_air_cooling_temperature_setpoint_sensor", default_high)
        valid = high - low >= 0.8
        low = np.where(valid, low, default_low)
        high = np.where(valid, high, default_high)
        if preparing:
            low = np.maximum(low, self.comfort[0])
            high = np.minimum(high, self.comfort[1] + 0.18)

        if self.last_temperature.size:
            step_change = np.clip(temperature - self.last_temperature, -1.2, 1.2)
            self.trend += self._trend_weight * (step_change - self.trend)
        self.last_temperature = temperature
        outlook = temperature + np.clip(
            self._forecast_steps * self.trend, -self._forecast_limit, self._forecast_limit
        )
        if occupied or preparing:
            heat_guard = 0.30 if upcoming else 0.08
            cool_guard = 0.26 if upcoming else 0.14
        else:
            heat_guard, cool_guard = -0.9, -0.9
        heat = np.maximum(low + heat_guard - outlook, 0)
        cool = np.maximum(outlook - high + cool_guard, 0)
        return heat, cool, low, high

    def get_action(self, obs):
        values = np.asarray(obs, dtype=float).reshape(-1)
        if values.size != self.observation_size:
            raise ValueError(f"Expected {self.observation_size} observations, received {values.size}")
        values = np.append(values, np.nan)
        occupied = self.now_index < 0 or values[self.now_index] > 0.5
        upcoming = occupied if self.soon_index < 0 else values[self.soon_index] > 0.5
        fallback = self.last_temperature if self.last_temperature.size else np.mean(self.comfort)
        temperature = self._kelvin(values[self.zone_temperature_indices], "zone_air_temperature_sensor", fallback)
        outside = self._kelvin(values[self.outside_indices], "outside_air_temperature_sensor", np.mean(self.comfort))
        water = self._kelvin(values[self.water_index], "supply_water_temperature_sensor", 328.0)
        heat, cool, low, high = self._requests(values, temperature, occupied, upcoming)

        continuous = np.full(self.n_continuous, -1.0, dtype=np.float32)
        discrete = np.zeros(self.n_discrete, dtype=np.int32)
        dampers = np.zeros_like(temperature)
        reheat = np.zeros_like(temperature)
        heating_request = 0.0
        for i, (ahu, group, slots) in enumerate(zip(self.ahus, self.groups, self.ahu_slots, strict=True)):
            if not group.size:
                continue
            heat_call = heat[group]
            cool_call = cool[group]
            largest = np.maximum(heat_call, cool_call).max()
            threshold = self._stop_request if self.running[i] else self._start_request
            self.running[i] = largest > threshold
            discrete[i] = self.running[i]

            ambient = outside[i]
            recirculation = 0.70
            supply = np.mean(temperature[group])
            pressure = 0.0
            if self.running[i]:
                heat_level = np.clip(heat_call / 1.15, 0.0, 1.0)
                cool_level = np.clip(cool_call / 0.95, 0.0, 1.0)
                demand = np.maximum(heat_level, cool_level)
                pressure = 208.0 + 355.0 * demand.max()**3
                dampers[group] = 0.10 + 0.78 * demand
                return_air = np.average(temperature[group], weights=dampers[group])
                if cool_call.max() <= threshold:
                    supply = np.median(low[group]) + 1.45
                    if ambient > return_air + 0.45:
                        recirculation = 0.0
                else:
                    supply = np.median(high[group]) - 1.95 - 4.6 * cool_level.max()
                    if ambient < return_air - 1.2:
                        recirculation = np.clip((supply - ambient) / (return_air - ambient), 0.0, 0.70)
                mixed = recirculation * return_air + (1.0 - recirculation) * ambient
                supply_min = self.action_scale.get(f"{ahu}_supply_air_temperature_setpoint", {}).get("min_native_value", 285.0)
                inlet = min(mixed, max(supply, supply_min))

                # A near-neutral outlet temp keeps a cool zone from being
                # dragged down by air that was cooled for its neighbors.
                discharge = low[group] + 0.52 + 2.10 * heat_level
                discharge = np.minimum(discharge, high[group] - 0.28)
                lift = np.maximum(discharge - inlet, 0)
                water_lift = max(water - inlet, 9.0)
                reheat[group] = np.where(
                    temperature[group] < low[group] + 0.70,
                    dampers[group] * np.sqrt(pressure / 1000.0) * lift / water_lift,
                    0.0,
                )
                if reheat[group].any():
                    heating_request = max(heating_request, float(heat_level.max()))

            temp_slot, pressure_slot, mixing_slot = slots
            continuous[temp_slot] = self._encode(f"{ahu}_supply_air_temperature_setpoint", supply, (285.0, 305.0))
            continuous[pressure_slot] = self._encode(f"{ahu}_supply_air_static_pressure_setpoint", pressure, (0.0, 2000.0))
            continuous[mixing_slot] = self._encode(f"{ahu}_recirculation_percentage_command", recirculation, (0.0, 1.0))

        pump_on = bool(reheat.any())
        discrete[-1] = pump_on
        pump = 2.2 + 6.3 * heating_request if pump_on else 0.0
        water_target = 314.5 + 17.0 * heating_request if pump_on else 310.0
        valves = np.clip(12.9 * reheat / np.sqrt(max(pump, 1.0)), 0.0, 1.0)
        continuous[self.damper_slots] = self._encode("supply_air_damper_percentage_command", dampers, (0.0, 1.0))
        continuous[self.valve_slots] = self._encode("reheat_valve_percentage_command", valves, (0.0, 1.0))
        if self.pump_slot is not None:
            continuous[self.pump_slot] = self._encode("differential_pressure_setpoint", pump, (0.0, 20.0))
        if self.water_slots:
            continuous[self.water_slots[0]] = self._encode("supply_water_temperature_setpoint", water_target, (310.0, 350.0))
        return {"continuous_action": np.clip(continuous, -1.0, 1.0), "discrete_action": discrete}


Controller = TrendResetController
