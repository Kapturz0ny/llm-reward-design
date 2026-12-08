import argparse
import json
from pathlib import Path
from typing import Any, Dict

import yaml
from stable_baselines3 import PPO

from llm_reward.envs import build_vec_env
from llm_reward.runner import evaluate_policy_episodes, record_agent_video


def load_config(config_path: Path) -> Dict[str, Any]:
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_artifacts(exp_name: str, checkpoint: str) -> tuple[Path, Path]:
    """Resolves paths for the model zip and VecNormalize statistics."""
    base_dir = Path("models") / exp_name
    model_path = (
        base_dir / "best" / "best_model.zip"
        if checkpoint == "best"
        else base_dir / "final" / "model.zip"
    )
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found at: {model_path}")

    vec_norm_path = model_path.parent / "vec_normalize.pkl"
    if not vec_norm_path.exists():
        vec_norm_path = base_dir / "final" / "vec_normalize.pkl"
    if not vec_norm_path.exists():
        raise FileNotFoundError(f"VecNormalize stats not found at: {vec_norm_path}")

    return model_path, vec_norm_path


def print_comparison_table(
    ppo_metrics: Dict[str, Any],
    rnd_metrics: Dict[str, Any],
) -> None:
    """Prints a formatted comparison table to the console."""
    print("\n" + "=" * 68)
    print(f"{'Metric':<30} | {'Trained PPO':>16} | {'Random Agent':>15}")
    print("-" * 68)
    print(
        f"{'Expert Reward (mean +/- std)':<30} | "
        f"{ppo_metrics['mean_reward']:>7.1f} +/- {ppo_metrics['std_reward']:<4.1f} | "
        f"{rnd_metrics['mean_reward']:>7.1f} +/- {rnd_metrics['std_reward']:<4.1f}"
    )
    print(
        f"{'Success Rate (%)':<30} | "
        f"{ppo_metrics['success_rate']:>15.1f}% | "
        f"{rnd_metrics['success_rate']:>14.1f}%"
    )
    print(
        f"{'Landed Outside Pad (%)':<30} | "
        f"{ppo_metrics['landed_outside_rate']:>15.1f}% | "
        f"{rnd_metrics['landed_outside_rate']:>14.1f}%"
    )
    print(
        f"{'Crash Rate (%)':<30} | "
        f"{ppo_metrics['crash_rate']:>15.1f}% | "
        f"{rnd_metrics['crash_rate']:>14.1f}%"
    )
    print(
        f"{'Timeout Rate (%)':<30} | "
        f"{ppo_metrics['timeout_rate']:>15.1f}% | "
        f"{rnd_metrics['timeout_rate']:>14.1f}%"
    )
    print(
        f"{'Final Distance to Pad':<30} | "
        f"{ppo_metrics['mean_final_distance']:>16.3f} | "
        f"{rnd_metrics['mean_final_distance']:>15.3f}"
    )
    print(
        f"{'Episode Length (steps)':<30} | "
        f"{ppo_metrics['mean_length']:>16.1f} | "
        f"{rnd_metrics['mean_length']:>15.1f}"
    )
    print("=" * 68 + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate trained PPO agent vs Random baseline."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/lunar_lander.yaml"),
        help="Path to the YAML configuration file.",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    exp_name = config["experiment_name"]
    eval_cfg = config.get("eval", {})

    checkpoint = str(eval_cfg.get("checkpoint", "best"))
    n_episodes = int(eval_cfg.get("n_episodes", 50))
    eval_seed = int(eval_cfg.get("seed", 99999))
    record_video = bool(eval_cfg.get("record_video", True))
    video_episodes = int(eval_cfg.get("video_episodes", 3))

    model_path, vec_norm_path = resolve_artifacts(exp_name, checkpoint)
    print(f"Loading model from: {model_path}")
    print(f"Loading VecNormalize stats from: {vec_norm_path}")

    if config["env"].get("reward_type") == "text2reward" and not config["env"].get("reward_file"):
        config["env"]["reward_file"] = str(
            Path("results") / exp_name / "text2reward" / "active_reward.py"
        )

    eval_env = build_vec_env(
        config["env"],
        seed=eval_seed,
        is_eval=True,
        vec_norm_path=vec_norm_path,
    )
    model = PPO.load(str(model_path), env=eval_env, device="cpu")

    print(f"Evaluating Trained PPO Agent ({n_episodes} episodes)...")
    ppo_metrics = evaluate_policy_episodes(eval_env, n_episodes, seed=eval_seed, model=model)

    print(f"Evaluating Random Agent ({n_episodes} episodes on identical seeds)...")
    rnd_metrics = evaluate_policy_episodes(eval_env, n_episodes, seed=eval_seed, model=None)

    eval_env.close()

    print_comparison_table(ppo_metrics, rnd_metrics)

    results_dir = Path("results") / exp_name
    results_dir.mkdir(parents=True, exist_ok=True)
    report_path = results_dir / "pilot_evaluation.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump({"trained_ppo": ppo_metrics, "random_agent": rnd_metrics}, f, indent=4)
    print(f"Saved evaluation metrics to: {report_path}")

    if record_video:
        video_dir = results_dir / "videos"
        print(f"Recording videos ({video_episodes} episodes each) to {video_dir}...")
        record_agent_video(
            config["env"],
            vec_norm_path,
            video_dir,
            prefix=f"ppo_{checkpoint}",
            n_episodes=video_episodes,
            seed=eval_seed,
            model_path=model_path,
        )
        record_agent_video(
            config["env"],
            vec_norm_path,
            video_dir,
            prefix="random_baseline",
            n_episodes=video_episodes,
            seed=eval_seed,
            model_path=None,
        )
        print(f"Videos saved in: {video_dir}")


if __name__ == "__main__":
    main()
