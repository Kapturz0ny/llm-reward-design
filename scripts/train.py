import argparse
from hashlib import sha256
from pathlib import Path
from typing import Any, Dict

import yaml

from llm_reward.rewards import GENERATED_REWARD_TYPES, verified_code
from llm_reward.runner import train_ppo_agent
from llm_reward.seeds import experiment_seed_pools


def load_config(config_path: Path) -> Dict[str, Any]:
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a single RL agent with PPO.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/lunar_lander.yaml"),
        help="Path to the YAML configuration file.",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    exp_name = config["experiment_name"]
    seed = experiment_seed_pools(config)["training_envs"].start

    models_dir = Path("models") / exp_name
    results_dir = Path("results") / exp_name

    method = config["env"].get("reward_type")
    if method in GENERATED_REWARD_TYPES:
        from llm_reward.llm import ReviewRequired, generate_reward

        search = config.get(method, {})
        artifact_dir = results_dir / method
        reward_file_cfg = config["env"].get("reward_file")
        reward_path = Path(reward_file_cfg) if reward_file_cfg else artifact_dir / "active_reward.py"
        if search.get("overwrite", False) and (reward_file_cfg or reward_path.exists()):
            raise ValueError(f"{method}.overwrite conflicts with an existing or configured reward_file. "
                             "Disable overwrite to reuse the reward or choose a new experiment without a file.")
        if reward_file_cfg and not reward_path.is_file():
            raise FileNotFoundError(f"Configured reward file not found: {reward_path}")

        if not reward_path.exists():
            try:
                reward_path = generate_reward(
                    method=method,
                    env_id=config["env"]["id"],
                    env_kwargs=config["env"].get("kwargs", {}),
                    artifact_dir=artifact_dir,
                    experiment_dir=results_dir,
                    training_seed=seed,
                    few_shot=bool(search.get("few_shot", False)),
                    max_fix_attempts=int(search.get("max_fix_attempts", 3)),
                )
            except ReviewRequired as exc:
                print(exc)
                print("After approval, repeat the same training command.")
                raise SystemExit(2) from None
        else:
            if not reward_file_cfg:
                verified_code(reward_path, method)
            print(f"[{method}] Reusing existing reward file: {reward_path}")

        config["env"]["reward_file"] = str(reward_path)
        config["reward_sha256"] = sha256(reward_path.read_bytes()).hexdigest()

    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    with (results_dir / "config.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(config, f)

    print(f"Starting training: {exp_name} (seed={seed})")
    train_ppo_agent(
        env_config=config["env"],
        ppo_config=config["ppo"],
        seed=seed,
        total_timesteps=int(config["total_timesteps"]),
        eval_freq=int(config["eval_freq"]),
        n_eval_episodes=int(config["n_eval_episodes"]),
        models_dir=models_dir,
        results_dir=results_dir,
        checkpoint=str(config.get("eval", {}).get("checkpoint", "best")),
    )
    print(f"Training completed. Artifacts saved to {models_dir} and {results_dir}.")


if __name__ == "__main__":
    main()
