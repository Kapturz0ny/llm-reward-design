import argparse
from pathlib import Path
from typing import Any, Dict

import yaml

from llm_reward.runner import train_ppo_agent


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
    seed = int(config["seed"])

    models_dir = Path("models") / exp_name
    results_dir = Path("results") / exp_name
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    if config["env"].get("reward_type") == "text2reward":
        from llm_reward.llm import generate_text2reward

        t2r_cfg = config.get("text2reward", {})
        t2r_dir = results_dir / "text2reward"
        reward_file_cfg = config["env"].get("reward_file")
        reward_path = Path(reward_file_cfg) if reward_file_cfg else (t2r_dir / "active_reward.py")

        if not reward_path.exists() or t2r_cfg.get("overwrite", False):
            reward_path = generate_text2reward(
                env_id=config["env"]["id"],
                env_kwargs=config["env"].get("kwargs", {}),
                artifact_dir=t2r_dir,
                few_shot=bool(t2r_cfg.get("few_shot", False)),
                max_fix_attempts=int(t2r_cfg.get("max_fix_attempts", 3)),
            )
        else:
            print(f"[Text2Reward] Reusing existing reward file: {reward_path}")

        config["env"]["reward_file"] = str(reward_path)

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
