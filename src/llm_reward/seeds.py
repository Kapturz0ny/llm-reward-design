from itertools import combinations
from typing import Any

TRAINING_EVAL_OFFSET = 10_000


def integer(value: Any, name: str, minimum: int) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}.")
    return value


def video_episode_count(eval_config: dict[str, Any], episodes: range) -> int:
    """Keep replay videos within the evaluated seed pool."""
    requested = integer(eval_config.get("video_episodes", 3), "eval.video_episodes", 1)
    return min(requested, len(episodes))


def experiment_seed_pools(config: dict[str, Any], *, evaluation_only: bool = False) -> dict[str, range]:
    """Validate the seed ranges before starting or resuming an experiment."""
    pools: dict[str, range] = {}
    if "seed" in config:
        train_seed = integer(config["seed"], "seed", 0)
        n_envs = integer(config["env"].get("n_envs", 1), "env.n_envs", 1)
        # EvalCallback advances one RNG stream after build_vec_env seeds its first reset.
        training_eval_seed = train_seed + TRAINING_EVAL_OFFSET
        pools["training_envs"] = range(train_seed, train_seed + n_envs)
        pools["training_eval_rng"] = range(training_eval_seed, training_eval_seed + 1)
    elif not evaluation_only:
        raise ValueError("A training seed is required.")
    if "pilot" in config:
        pilot = config["pilot"]
        pilot_seed = integer(pilot["seed"], "pilot.seed", 0)
        pilot_count = integer(pilot["n_episodes"], "pilot.n_episodes", 1)
        pools["pilot"] = range(pilot_seed, pilot_seed + pilot_count)

    test = config.get("eval", {})
    test_seed = integer(test.get("seed", 99999), "eval.seed", 0)
    test_count = integer(test.get("n_episodes", 50), "eval.n_episodes", 1)
    pools["reserved_test"] = range(test_seed, test_seed + test_count)

    method = config["env"].get("reward_type")
    if method not in ("eureka", "text2reward"):
        # A baseline can be evaluated from either search configuration.
        method = "eureka" if "eureka" in config and "text2reward" not in config else "text2reward"
    search = config.get(method, {})
    val_seed = integer(search.get("val_seed", 50000), f"{method}.val_seed", 0)
    val_count = integer(search.get("val_episodes", 30), f"{method}.val_episodes", 1)
    pools["reserved_validation"] = range(val_seed, val_seed + val_count)

    for (name, left), (other, right) in combinations(pools.items(), 2):
        if max(left.start, right.start) < min(left.stop, right.stop):
            raise ValueError(f"Overlapping seed pools: {name} and {other}.")
    return pools
