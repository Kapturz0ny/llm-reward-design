import argparse
from pathlib import Path
from typing import Any, Dict

import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from stable_baselines3.common.utils import set_random_seed

from llm_reward.envs import build_vec_env


class SaveVecNormalizeCallback(BaseCallback):
    """Saves VecNormalize statistics from the training env whenever triggered."""

    def __init__(self, save_path: Path, verbose: int = 0) -> None:
        super().__init__(verbose)
        self.save_path = save_path

    def _on_step(self) -> bool:
        self.save_path.parent.mkdir(parents=True, exist_ok=True)
        vec_env = self.model.get_vec_normalize_env()
        if vec_env is not None:
            vec_env.save(str(self.save_path))
        return True


def load_config(config_path: Path) -> Dict[str, Any]:
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train RL agent with PPO.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/lunar_lander_expert.yaml"),
        help="Path to the YAML configuration file.",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    exp_name = config["experiment_name"]
    seed = config["seed"]

    set_random_seed(seed)

    models_dir = Path("models") / exp_name
    results_dir = Path("results") / exp_name
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    with (results_dir / "config.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(config, f)

    train_env = build_vec_env(config["env"], seed=seed, is_eval=False)
    eval_env = build_vec_env(config["env"], seed=seed, is_eval=True)

    n_envs = config["env"].get("n_envs", 1)
    adjusted_eval_freq = max(config["eval_freq"] // n_envs, 1)

    best_dir = models_dir / "best"
    save_vec_norm_cb = SaveVecNormalizeCallback(save_path=best_dir / "vec_normalize.pkl")

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=str(best_dir),
        log_path=str(results_dir / "eval_logs"),
        eval_freq=adjusted_eval_freq,
        n_eval_episodes=config["n_eval_episodes"],
        deterministic=True,
        render=False,
        callback_on_new_best=save_vec_norm_cb,
    )

    model = PPO(
        env=train_env,
        seed=seed,
        tensorboard_log=str(results_dir / "tb_logs"),
        **config["ppo"],
    )

    print(f"Starting training: {exp_name} (seed={seed})")
    model.learn(
        total_timesteps=config["total_timesteps"],
        callback=eval_callback,
        progress_bar=True,
    )

    final_dir = models_dir / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    model.save(str(final_dir / "model.zip"))
    train_env.save(str(final_dir / "vec_normalize.pkl"))

    train_env.close()
    eval_env.close()
    print(f"Training completed. Artifacts saved to {models_dir} and {results_dir}.")


if __name__ == "__main__":
    main()
