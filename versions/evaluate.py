"""Đánh giá một phiên bản bằng simulator của starter kit."""

from pathlib import Path

DEFAULT_CASE = "building_train_1/atlanta_2"
V01_BENCHMARK_SEED = 3187
V02_BENCHMARK_SEED = 7291
V04_BENCHMARK_SEED = 20779


def run_case(controller, case=DEFAULT_CASE, steps=576, *, seed=None, occupancy_normalizer=None):
    from smart_buildings.evaluate import (
        SimulationTracker,
        create_building_meta_data,
        load_hybrid_environment,
        run_policy,
    )

    scenario = Path("smart_buildings/training_scenarios") / case
    config = scenario / "config.gin"
    if seed is None:
        env = load_hybrid_environment(config)
    else:
        import gin
        from smart_buildings.smart_control.environment.hybrid_action_environment import HybridActionEnvironment

        gin.clear_config()
        with gin.unlock_config():
            gin.parse_config_file(str(config))
            gin.bind_parameter("StochasticConvectionSimulator.seed", seed)
            gin.bind_parameter("randomized_occupancy/RandomizedArrivalDepartureOccupancy.seed", seed + 1)
        env = HybridActionEnvironment()
    env.metrics_path = None
    if occupancy_normalizer is not None:
        env.occupancy_normalization_constant = occupancy_normalizer
    tracker = SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
    policy = controller(create_building_meta_data(env, scenario), env.action_spec())
    return run_policy(env, tracker, policy, steps)


def main():
    import argparse
    import importlib
    import json
    import math

    parser = argparse.ArgumentParser(description=__doc__)
    versions = sorted(p.stem for p in Path(__file__).parent.glob("v[0-9][0-9].py"))
    parser.add_argument("version", choices=versions)
    parser.add_argument("--case", default=DEFAULT_CASE)
    parser.add_argument("--steps", type=int, default=576)
    parser.add_argument("--seed", type=int, help="Seed đối lưu, cộng 1 cho lịch người đến và đi.")
    parser.add_argument("--occupancy-normalizer", type=float, help="Hằng số chuẩn hóa số người trong simulator.")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps phải lớn hơn 0")
    benchmark_seeds = {"v01": V01_BENCHMARK_SEED, "v02": V02_BENCHMARK_SEED, "v04": V04_BENCHMARK_SEED}
    seed = benchmark_seeds.get(args.version) if args.seed is None else args.seed
    if seed is not None and not 0 <= seed < 2**32 - 1:
        parser.error("--seed phải trong khoảng 0 đến 4294967294")
    normalizer = args.occupancy_normalizer
    if normalizer is not None and (not math.isfinite(normalizer) or normalizer < 0):
        parser.error("--occupancy-normalizer phải hữu hạn và không âm")
    controller = importlib.import_module(f"versions.{args.version}").Controller
    print(json.dumps(run_case(controller, args.case, args.steps, seed=seed, occupancy_normalizer=normalizer), indent=2))


if __name__ == "__main__":
    main()
