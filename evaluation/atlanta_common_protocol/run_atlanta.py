"""Run one controller under the report's fixed Atlanta evaluation protocol."""

import argparse
import csv
import hashlib
import importlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

SCENARIO = "building_train_1/atlanta_2"
STEPS = 8641
CONVECTION_SEED = 3187
OCCUPANCY_SEED = 3188
OCCUPANCY_NORMALIZER = 125.0
WEIGHTS = (0.6, 0.2, 0.2)
STEP_TOLERANCE = 1e-6
METRICS = ("comfort_penalty", "energy_cost_penalty", "carbon_penalty", "reward")
TRACE_COLUMNS = (
    "step", "timestamp", "normalized_productivity_regret", "normalized_energy_cost",
    "normalized_carbon_emission", *METRICS,
)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--id", required=True)
    parser.add_argument("--controller", required=True, help="Import path as module:class")
    parser.add_argument("--import-path", type=Path, action="append", default=[])
    parser.add_argument("--kwargs", type=Path)
    parser.add_argument("--smoke-steps", type=int)
    args = parser.parse_args()

    repo = args.repo.resolve()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    kwargs = json.loads(args.kwargs.read_text()) if args.kwargs else {}
    target_steps = args.smoke_steps if args.smoke_steps is not None else STEPS
    if not 1 <= target_steps <= STEPS:
        parser.error("--smoke-steps must be between 1 and 8641")
    trace_path = out / f"{args.id}.csv"
    summary_path = out / f"{args.id}.json"
    if trace_path.exists() or summary_path.exists():
        parser.error(f"{args.id} already exists in {out}")

    os.chdir(repo)
    import_paths = args.import_path
    local_source = Path(__file__).resolve().with_name("local_source")
    if not import_paths and local_source.is_dir():
        import_paths = [local_source]
    sys.path[:0] = [*(str(path.resolve()) for path in import_paths), str(repo)]

    import gin
    from smart_buildings.evaluate import create_building_meta_data, get_policy_action, validate_action
    from smart_buildings.smart_control.environment.hybrid_action_environment import HybridActionEnvironment

    module_name, class_name = args.controller.split(":", 1)
    module = importlib.import_module(module_name)
    controller = getattr(module, class_name)
    scenario_path = Path("smart_buildings/training_scenarios") / SCENARIO
    config = scenario_path / "config.gin"
    git = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    started = time.monotonic()

    gin.clear_config()
    with gin.unlock_config():
        gin.parse_config_file(str(config))
        gin.bind_parameter("StochasticConvectionSimulator.seed", CONVECTION_SEED)
        gin.bind_parameter("randomized_occupancy/RandomizedArrivalDepartureOccupancy.seed", OCCUPANCY_SEED)
    env = HybridActionEnvironment()
    env.metrics_path = None
    env.occupancy_normalization_constant = OCCUPANCY_NORMALIZER
    action_spec = env.action_spec()
    metadata = create_building_meta_data(env, scenario_path)
    policy = controller(metadata, action_spec, **kwargs)
    obs, _ = env.reset()
    initial_timestamp = env.current_simulation_timestamp.isoformat()

    # Save the reward response used to calculate the simulator's actual reward.
    original_reward_response = env.get_reward_info_and_response
    response = None

    def record_reward_response():
        nonlocal response
        reward_info, response = original_reward_response()
        return reward_info, response

    env.get_reward_info_and_response = record_reward_response
    metric_values = {metric: [] for metric in METRICS}
    maximum_error = 0.0
    last_timestamp = None
    with trace_path.with_suffix(".csv.part").open("x", newline="") as trace:
        writer = csv.writer(trace)
        writer.writerow(TRACE_COLUMNS)
        for step in range(1, target_steps + 1):
            response = None
            action = validate_action(get_policy_action(policy, obs), action_spec)
            obs, reward, terminated, truncated, _ = env.step(action)
            if response is None:
                raise RuntimeError(f"Reward response missing at step {step}")
            actual_weights = (
                response.productivity_weight, response.energy_cost_weight,
                response.carbon_emission_weight,
            )
            if any(not math.isclose(actual, expected, abs_tol=1e-7)
                   for actual, expected in zip(actual_weights, WEIGHTS)):
                raise RuntimeError(f"Unexpected reward weights at step {step}: {actual_weights}")
            normalized = (
                response.normalized_productivity_regret, response.normalized_energy_cost,
                response.normalized_carbon_emission,
            )
            penalties = tuple(weight * value for weight, value in
                              zip((-WEIGHTS[0], WEIGHTS[1], WEIGHTS[2]), normalized))
            error = abs(math.fsum(penalties) + reward)
            if not math.isfinite(error) or error > STEP_TOLERANCE:
                raise RuntimeError(f"Reward reconciliation failed at step {step}: {error}")
            maximum_error = max(maximum_error, error)
            for metric, value in zip(METRICS, (*penalties, reward)):
                metric_values[metric].append(value)
            last_timestamp = env.current_simulation_timestamp.isoformat()
            writer.writerow((step, last_timestamp, *normalized, *penalties, reward))
            if step % 500 == 0 or step == target_steps:
                trace.flush()
                print(f"{args.id} {step}/{target_steps} ({time.monotonic() - started:.1f} s)", flush=True)
            if truncated or terminated != (step == STEPS):
                raise RuntimeError(f"Unexpected episode status at {step}: {terminated=}, {truncated=}")

    means = {f"mean_{metric}_x1000": math.fsum(values) * 1000 / target_steps
             for metric, values in metric_values.items()}
    source_file = Path(module.__file__).resolve()
    summary = {
        "id": args.id, "source": "offline", "scenario": SCENARIO,
        "steps": target_steps, "complete_episode": target_steps == STEPS,
        "start_simulation_timestamp": initial_timestamp,
        "last_simulation_timestamp": last_timestamp,
        "convection_seed": CONVECTION_SEED, "occupancy_seed": OCCUPANCY_SEED,
        "occupancy_normalization_constant": OCCUPANCY_NORMALIZER,
        "reward_weights": WEIGHTS, "simulator_git_head": git,
        "controller": args.controller, "controller_source_sha256": sha256(source_file),
        "controller_parameters": kwargs,
        "scenario_config_sha256": sha256(config),
        "package_versions": {package: importlib.metadata.version(package)
                             for package in ("numpy", "numba", "pandas", "protobuf")},
        "trace_file": trace_path.name,
        "total_reward": math.fsum(metric_values["reward"]),
        **means, "max_abs_step_reconciliation_error": maximum_error,
        "seconds": time.monotonic() - started,
    }
    trace_path.with_suffix(".csv.part").rename(trace_path)
    summary_path.with_suffix(".json.part").write_text(json.dumps(summary, indent=2) + "\n")
    summary_path.with_suffix(".json.part").rename(summary_path)


if __name__ == "__main__":
    main()
