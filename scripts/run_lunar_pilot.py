import argparse
import json
import math
import platform
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from typing import Any

import yaml

from llm_reward.envs import build_vec_env
from llm_reward.runner import (
    evaluate_policy_episodes,
    evaluate_saved_model,
    prepare_experiment_dirs,
    train_ppo_agent,
)
from llm_reward.seeds import experiment_seed_pools, integer


def run_pilot(config: dict[str, Any]) -> Path:
    name = config["experiment_name"]
    if not isinstance(name, str) or not name or Path(name).name != name or name == "..":
        raise ValueError("experiment_name must be a single directory name.")
    env = config["env"]
    if env["id"] != "LunarLander-v3" or env.get("reward_type", "expert") != "expert":
        raise ValueError("The LunarLander-v3 pilot requires expert reward.")
    kwargs = env.get("kwargs", {})
    if kwargs.get("continuous", False) or not kwargs.get("enable_wind", True):
        raise ValueError("The pilot uses discrete actions and wind.")
    winds = config["pilot"]["wind_powers"]
    if not isinstance(winds, list) or not winds or any(
        type(w) not in (int, float) or not math.isfinite(w) or w < 0 for w in winds
    ):
        raise ValueError("pilot.wind_powers must be a list of finite nonnegative numbers.")
    if len(set(winds)) != len(winds):
        raise ValueError("pilot.wind_powers contains duplicate conditions.")
    for field in ("total_timesteps", "eval_freq", "n_eval_episodes"):
        integer(config[field], field, 1)
    pools = experiment_seed_pools(config)
    episodes = pools["pilot"]
    n_steps = integer(config["ppo"].get("n_steps", 2048), "ppo.n_steps", 1)
    rollout = n_steps * len(pools["training_envs"])
    num_rollouts = (config["total_timesteps"] + rollout - 1) // rollout
    versions = {
        package: version(package) for package in ("gymnasium", "torch", "stable-baselines3", "box2d")
    }
    models_dir, results_dir = prepare_experiment_dirs(name)
    report_path = results_dir / "pilot.json"
    report: dict[str, Any] = {
        "config": config,
        "versions": {"python": platform.python_version(), **versions},
        "checkpoint": "final",
        "rollout_timesteps": rollout,
        "trained_timesteps_per_condition": num_rollouts * rollout,
        "seed_pools": {
            key: {"first": pool.start, "last": pool.stop - 1} for key, pool in pools.items()
        },
        "conditions": [],
    }
    # Claim the run before training, including when two processes passed the directory check.
    with report_path.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2)

    for wind in winds:
        wind = float(wind)
        condition = f"wind_{wind}"
        env_config = {**env, "kwargs": {**kwargs, "enable_wind": True, "wind_power": wind}}
        print(f"Training expert PPO with wind_power={wind} ...", flush=True)
        start = perf_counter()
        model_path, vec_norm_path = train_ppo_agent(
            env_config=env_config,
            ppo_config=config["ppo"],
            seed=config["seed"],
            total_timesteps=config["total_timesteps"],
            eval_freq=config["eval_freq"],
            n_eval_episodes=config["n_eval_episodes"],
            models_dir=models_dir / condition,
            results_dir=results_dir / condition,
            checkpoint="final",
        )
        elapsed = perf_counter() - start
        ppo_metrics = evaluate_saved_model(
            env_config, model_path, vec_norm_path, n_episodes=len(episodes), seed=episodes.start,
            include_episodes=True,
        )
        random_env = build_vec_env(env_config, seed=episodes.start, is_eval=True)
        try:
            random_metrics = evaluate_policy_episodes(
                random_env, n_episodes=len(episodes), seed=episodes.start, include_episodes=True
            )
        finally:
            random_env.close()
        report["conditions"].append({
            "wind_power": wind,
            "train_seconds": elapsed,
            "model_path": str(model_path),
            "vec_norm_path": str(vec_norm_path),
            "ppo": ppo_metrics,
            "random": random_metrics,
        })
        # Keep the last complete condition readable if the following training run fails.
        temp = report_path.with_suffix(".tmp")
        temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temp.replace(report_path)
    return report_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare expert PPO and random LunarLander policies.")
    parser.add_argument("--config", type=Path, default=Path("configs/lunar_pilot.yaml"))
    args = parser.parse_args()
    with args.config.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    print(f"Saved pilot report to {run_pilot(config)}")


if __name__ == "__main__":
    main()
