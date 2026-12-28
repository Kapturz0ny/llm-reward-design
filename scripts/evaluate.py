import argparse
import json
from hashlib import sha256
from pathlib import Path
from typing import Any, Dict

import yaml

from llm_reward.envs import build_vec_env
from llm_reward.rewards import GENERATED_REWARD_TYPES, verified_code
from llm_reward.runner import evaluate_policy_episodes, evaluate_saved_model, record_agent_video
from llm_reward.seeds import experiment_seed_pools, video_episode_count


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
    parser.add_argument(
        "--validation",
        action="store_true",
        help="Use the configured validation episodes and save outputs under validation/.",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    pools = experiment_seed_pools(config, evaluation_only=True)
    episodes = pools["reserved_validation" if args.validation else "reserved_test"]
    eval_cfg = config.get("eval", {})

    checkpoint = str(eval_cfg.get("checkpoint", "best"))
    n_episodes = len(episodes)
    eval_seed = episodes.start
    record_video = bool(eval_cfg.get("record_video", True))
    video_episodes = video_episode_count(eval_cfg, episodes) if record_video else 0

    run_name = f"{args.config.stem}_random" if args.random else config["experiment_name"]
    results_dir = Path("results") / run_name
    output_dir = results_dir / "validation" if args.validation else results_dir
    env_cfg = config["env"].copy()
    split = "validation" if args.validation else "test"
    print(f"Evaluating on {split} episodes (n={n_episodes}, seed={eval_seed})...")

    if args.random:
        label = "Random Agent"
        video_prefix = "random_baseline"
        model_path = vec_norm_path = None
        env_cfg["reward_type"] = "expert"
        env_cfg["reward_file"] = None
        eval_env = build_vec_env(env_cfg, seed=eval_seed, is_eval=True)
        try:
            metrics = evaluate_policy_episodes(
                eval_env, n_episodes, seed=eval_seed, include_episodes=True,
            )
        finally:
            eval_env.close()
    else:
        label = f"PPO ({checkpoint})"
        video_prefix = f"ppo_{checkpoint}"
        model_path, vec_norm_path = resolve_artifacts(run_name, checkpoint)
        print(f"Loading model from: {model_path}")
        print(f"Loading VecNormalize stats from: {vec_norm_path}")
        method = env_cfg.get("reward_type")
        if method in GENERATED_REWARD_TYPES and not env_cfg.get("reward_file"):
            active = results_dir / method / "active_reward.py"
            verified_code(active, method)
            env_cfg["reward_file"] = str(active)
        policy = {
            "experiment_name": run_name,
            "config_sha256": sha256(args.config.read_bytes()).hexdigest(),
            "model_sha256": sha256(model_path.read_bytes()).hexdigest(),
            "vec_normalize_sha256": sha256(vec_norm_path.read_bytes()).hexdigest(),
        }
        metrics = evaluate_saved_model(
            env_cfg, model_path, vec_norm_path, n_episodes, seed=eval_seed, include_episodes=True,
        )
        metrics["policy"] = policy

    report = json.dumps({"split": split, **metrics}, indent=4, allow_nan=False)
    print_metrics_table(label, metrics)
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.random:
        with (output_dir / "config.yaml").open("w", encoding="utf-8") as f:
            yaml.safe_dump({**config, "experiment_name": run_name, "env": env_cfg}, f)
    report_path = output_dir / "evaluation.json"
    report_path.write_text(report + "\n", encoding="utf-8")
    print(f"Saved evaluation metrics to: {report_path}")

    if record_video:
        video_dir = output_dir / "videos"
        print(f"Recording {label} video ({video_episodes} episodes) to {video_dir}...")
        record_agent_video(
            env_cfg,
            vec_norm_path=vec_norm_path,
            video_dir=video_dir,
            prefix=video_prefix,
            n_episodes=video_episodes,
            seed=eval_seed,
            model_path=model_path,
        )
        print(f"Video saved in: {video_dir}")


if __name__ == "__main__":
    main()
