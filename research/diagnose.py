#!/usr/bin/env python3
"""Measure reward loss for versions.v01 on the local Smart Buildings simulator."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np


def run_case(repo: Path, case: str, steps: int) -> dict:
    sys.path.insert(0, str(repo))
    from smart_buildings.evaluate import (  # noqa: PLC0415
        create_building_meta_data,
        load_hybrid_environment,
        validate_action,
    )
    from smart_buildings.smart_control.utils.conversion_utils import (  # noqa: PLC0415
        proto_to_pandas_timestamp,
    )
    from versions.v01 import Controller  # noqa: PLC0415

    scenario = repo / "smart_buildings/training_scenarios" / case
    if not (scenario / "config.gin").is_file():
        raise FileNotFoundError(scenario / "config.gin")
    env = load_hybrid_environment(scenario / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    meta = create_building_meta_data(env, scenario)
    policy = Controller(meta, env.action_spec())
    obs, _ = env.reset()
    rf = env.reward_function
    weights = (float(rf._productivity_weight), float(rf._energy_cost_weight),
               float(rf._carbon_emission_weight))
    weight_sum = sum(weights)
    schedule = env.building.simulator._hvac.schedule
    started = time.monotonic()
    loss = defaultdict(float)
    kwh = defaultdict(float)
    windows = defaultdict(lambda: defaultdict(float))
    signals = defaultdict(float)
    zone_stats = defaultdict(lambda: defaultdict(float))
    n = 0
    reward_sum = 0.0
    max_gap = 0.0
    for i in range(steps):
        pre_now = bool(obs[policy.now_index] > 0.5) if policy.now_index >= 0 else True
        pre_soon = bool(obs[policy.soon_index] > 0.5) if policy.soon_index >= 0 else pre_now
        action = validate_action(policy.get_action(obs), env.action_spec())
        obs, reward, terminated, truncated, _ = env.step(action)
        n += 1
        reward_sum += float(reward)
        info, response = env.get_reward_info_and_response()
        start = proto_to_pandas_timestamp(info.start_timestamp)
        end = proto_to_pandas_timestamp(info.end_timestamp)
        seconds = (end - start).total_seconds()
        fan = sum(float(x.blower_electrical_energy_rate) for x in info.air_handler_reward_infos.values())
        chiller = sum(abs(float(x.air_conditioning_electrical_energy_rate)) for x in info.air_handler_reward_infos.values())
        pump = sum(float(x.pump_electrical_energy_rate) for x in info.boiler_reward_infos.values())
        gas = sum(float(x.natural_gas_heating_energy_rate) for x in info.boiler_reward_infos.values())
        heat_pump = sum(abs(float(x.pump_electrical_energy_rate)) +
                        abs(float(x.electricity_heating_energy_rate))
                        for x in info.heat_pump_reward_infos.values())
        electric = fan + chiller + pump + heat_pump
        power = {"fan": fan, "chiller": chiller, "pump": pump,
                 "heat_pump": heat_pump, "gas": gas}
        for key, value in power.items():
            kwh[key] += value * seconds / 3.6e6

        max_cost = (rf._electricity_energy_cost.cost(start, end, rf._max_electricity_rate)
                    + rf._natural_gas_energy_cost.cost(start, end, rf._max_natural_gas_rate))
        max_carbon = (rf._electricity_energy_cost.carbon(start, end, rf._max_electricity_rate)
                      + rf._natural_gas_energy_cost.carbon(start, end, rf._max_natural_gas_rate))
        electric_cost = rf._electricity_energy_cost.cost(start, end, electric)
        gas_cost = rf._natural_gas_energy_cost.cost(start, end, gas)
        electric_carbon = rf._electricity_energy_cost.carbon(start, end, electric)
        gas_carbon = rf._natural_gas_energy_cost.carbon(start, end, gas)
        parts = {
            "comfort": -float(response.normalized_productivity_regret) * weights[0] / weight_sum,
            "electric_cost": electric_cost / max_cost * weights[1] / weight_sum if max_cost else 0.0,
            "gas_cost": gas_cost / max_cost * weights[1] / weight_sum if max_cost else 0.0,
            "electric_carbon": electric_carbon / max_carbon * weights[2] / weight_sum if max_carbon else 0.0,
            "gas_carbon": gas_carbon / max_carbon * weights[2] / weight_sum if max_carbon else 0.0,
        }
        gap = abs(sum(parts.values()) + float(reward))
        max_gap = max(max_gap, gap)
        if gap > 1e-6:
            raise AssertionError(f"reward decomposition mismatch at step {i}: {gap}")
        for key, value in parts.items():
            loss[key] += value
        for key in ("fan", "chiller", "pump", "heat_pump"):
            loss[key] += ((parts["electric_cost"] + parts["electric_carbon"])
                          * power[key] / electric) if electric else 0.0
        loss["gas_total"] += parts["gas_cost"] + parts["gas_carbon"]

        occupied = float(response.total_occupancy) > 0.0
        if pre_now:
            window = "work_occupied" if occupied else "work_empty"
        elif pre_soon:
            window = "before_comfort"
        else:
            window = "off_hours"
        w = windows[window]
        w["steps"] += 1
        w["loss"] += -float(reward)
        w["comfort"] += parts["comfort"]
        w["electric"] += parts["electric_cost"] + parts["electric_carbon"]
        w["gas"] += parts["gas_cost"] + parts["gas_carbon"]

        ahu_on = int(np.count_nonzero(action["discrete_action"][:-1]))
        pump_on = bool(action["discrete_action"][-1])
        reheat_on = int(np.count_nonzero(action["continuous_action"][policy.valve_slots] > -0.999))
        signals["ahu_on_steps"] += ahu_on > 0
        signals["ahu_on_units"] += ahu_on
        signals["pump_on_steps"] += pump_on
        signals["valve_open_zone_steps"] += reheat_on
        if chiller > 10 and gas > 10:
            signals["cooling_and_gas_steps"] += 1
            signals["cooling_and_gas_chiller_kwh"] += chiller * seconds / 3.6e6
            signals["cooling_and_gas_gas_kwh"] += gas * seconds / 3.6e6
            signals["cooling_and_gas_loss"] += (parts["gas_cost"] + parts["gas_carbon"]
                                               + (parts["electric_cost"] + parts["electric_carbon"])
                                               * chiller / electric)
        if chiller > 10 and reheat_on:
            signals["cooling_and_valve_steps"] += 1
        if window == "off_hours":
            signals["off_ahu_steps"] += ahu_on > 0
            signals["off_pump_steps"] += pump_on
        if window == "work_empty":
            signals["empty_work_ahu_steps"] += ahu_on > 0
            signals["empty_work_pump_steps"] += pump_on

        for zname, z in info.zone_reward_infos.items():
            occupancy = float(z.average_occupancy)
            if occupancy <= 0:
                continue
            delta = max(float(z.heating_setpoint_temperature - z.zone_air_temperature),
                        float(z.zone_air_temperature - z.cooling_setpoint_temperature), 0.0)
            zone_stats[zname]["occupant_steps"] += occupancy
            zone_stats[zname]["occupant_degree_steps"] += occupancy * delta
            zone_stats[zname]["outside_occupant_steps"] += occupancy * (delta > 0)
            zone_stats[zname]["max_deviation_k"] = max(zone_stats[zname]["max_deviation_k"], delta)
        if (i + 1) % 2160 == 0:
            print(f"{case}: {i + 1}/{steps}, reward={reward_sum:.4f}, "
                  f"elapsed={time.monotonic()-started:.0f}s", flush=True)
        if terminated or truncated:
            break
    worst = sorted(zone_stats.items(), key=lambda x: x[1]["occupant_degree_steps"], reverse=True)[:5]
    return {
        "case": case, "steps": n, "reward": reward_sum, "loss": -reward_sum,
        "elapsed_seconds": time.monotonic() - started,
        "zones": len(meta["zone_action_indices"]), "ahus": len(meta["ahu_zone_assignments"]),
        "schedule": {"morning_start_hour": schedule.morning_start_hour,
                     "evening_start_hour": schedule.evening_start_hour},
        "components": dict(loss), "kwh": dict(kwh),
        "windows": {key: dict(value) for key, value in windows.items()},
        "signals": dict(signals),
        "comfort": {"occupant_steps": sum(x["occupant_steps"] for x in zone_stats.values()),
                    "outside_occupant_steps": sum(x["outside_occupant_steps"] for x in zone_stats.values()),
                    "occupant_degree_steps": sum(x["occupant_degree_steps"] for x in zone_stats.values()),
                    "worst_zones": [{"zone": k, **dict(v)} for k, v in worst]},
        "max_step_reconstruction_error": max_gap,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case")
    parser.add_argument("--steps", type=int, default=8640)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run_case(args.repo.resolve(), args.case, args.steps)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
