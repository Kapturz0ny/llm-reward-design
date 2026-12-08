import argparse
import copy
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


def print_metrics_table(agent_label: str, metrics: Dict[str, Any]) -> None:
    """Prints a formatted evaluation table for a single agent."""
    print("\n" + "=" * 54)
    print(f"{'Metric':<32} | {agent_label:>19}")
    print("-" * 54)
    print(
        f"{'Expert Reward (mean +/- std)':<32} | "
        f"{metrics['mean_reward']:>7.1f} +/- {metrics['std_reward']:<7.1f}"
    )
    print(f"{'Success Rate (%)':<32} | {metrics['success_rate']:>18.1f}%")
    print(f"{'Landed Outside Pad (%)':<32} | {metrics['landed_outside_rate']:>18.1f}%")
    print(f"{'Crash Rate (%)':<32} | {metrics['crash_rate']:>18.1f}%")
    print(f"{'Timeout Rate (%)':<32} | {metrics['timeout_rate']:>18.1f}%")
    print(f"{'Final Distance to Pad':<32} | {metrics['mean_final_distance']:>19.3f}")
    print(f"{'Episode Length (steps)':<32} | {metrics['mean_length']:>19.1f}")
    print("=" * 54 + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate a trained PPO agent (or the random baseline with --random)."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/lunar_lander.yaml"),
        help="Path to the YAML configuration file.",
    )
    parser.add_argument(
        "--random",
        action="store_true",
        help="Evaluate a uniform random agent baseline into results/<config_stem>_random/.",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    eval_cfg = config.get("eval", {})

    checkpoint = str(eval_cfg.get("checkpoint", "best"))
    n_episodes = int(eval_cfg.get("n_episodes", 50))
    eval_seed = int(eval_cfg.get("seed", 99999))
    record_video = bool(eval_cfg.get("record_video", True))
    video_episodes = int(eval_cfg.get("video_episodes", 3))

    if args.random:
        run_name = f"{args.config.stem}_random"
        results_dir = Path("results") / run_name
        results_dir.mkdir(parents=True, exist_ok=True)

        env_cfg = copy.deepcopy(config["env"])
        env_cfg["reward_type"] = "expert"
        env_cfg["reward_file"] = None

        with (results_dir / "config.yaml").open("w", encoding="utf-8") as f:
            yaml.safe_dump({**config, "experiment_name": run_name, "env": env_cfg}, f)

        eval_env = build_vec_env(env_cfg, seed=eval_seed, is_eval=True)
        print(f"Evaluating Random Baseline ({n_episodes} episodes, seed={eval_seed})...")
        metrics = evaluate_policy_episodes(eval_env, n_episodes, seed=eval_seed, model=None)
        eval_env.close()

        print_metrics_table("Random Agent", metrics)

        report_path = results_dir / "evaluation.json"
        with report_path.open("w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=4)
        print(f"Saved evaluation metrics to: {report_path}")

        if record_video:
            video_dir = results_dir / "videos"
            print(f"Recording random baseline video ({video_episodes} episodes) to {video_dir}...")
            record_agent_video(
                env_cfg,
                vec_norm_path=None,
                video_dir=video_dir,
                prefix="random_baseline",
                n_episodes=video_episodes,
                seed=eval_seed,
                model_path=None,
            )
            print(f"Video saved in: {video_dir}")
        return

    # Standard trained PPO evaluation
    exp_name = config["experiment_name"]
    results_dir = Path("results") / exp_name
    results_dir.mkdir(parents=True, exist_ok=True)

    model_path, vec_norm_path = resolve_artifacts(exp_name, checkpoint)
    print(f"Loading model from: {model_path}")
    print(f"Loading VecNormalize stats from: {vec_norm_path}")

    env_cfg = copy.deepcopy(config["env"])
    if env_cfg.get("reward_type") == "text2reward" and not env_cfg.get("reward_file"):
        env_cfg["reward_file"] = str(results_dir / "text2reward" / "active_reward.py")

    eval_env = build_vec_env(
        env_cfg,
        seed=eval_seed,
        is_eval=True,
        vec_norm_path=vec_norm_path,
    )
    model = PPO.load(str(model_path), env=eval_env, device="cpu")

    print(f"Evaluating Trained PPO Agent ({n_episodes} episodes, seed={eval_seed})...")
    metrics = evaluate_policy_episodes(eval_env, n_episodes, seed=eval_seed, model=model)
    eval_env.close()

    print_metrics_table(f"PPO ({checkpoint})", metrics)

    report_path = results_dir / "evaluation.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)
    print(f"Saved evaluation metrics to: {report_path}")

    if record_video:
        video_dir = results_dir / "videos"
        print(f"Recording PPO video ({video_episodes} episodes) to {video_dir}...")
        record_agent_video(
            env_cfg,
            vec_norm_path=vec_norm_path,
            video_dir=video_dir,
            prefix=f"ppo_{checkpoint}",
            n_episodes=video_episodes,
            seed=eval_seed,
            model_path=model_path,
        )
        print(f"Video saved in: {video_dir}")


if __name__ == "__main__":
    main()
