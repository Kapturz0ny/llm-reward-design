import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import gymnasium as gym
import numpy as np
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecEnv, VecVideoRecorder

from llm_reward.envs import build_vec_env


def load_config(config_path: Path) -> Dict[str, Any]:
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_artifacts(exp_name: str, checkpoint: str) -> tuple[Path, Path]:
    """Resolves paths for the model zip and VecNormalize statistics."""
    base_dir = Path("models") / exp_name
    if checkpoint == "best":
        model_path = base_dir / "best" / "best_model.zip"
    else:
        model_path = base_dir / "final" / "model.zip"

    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found at: {model_path}")

    # Prefer vec_normalize from the checkpoint folder, fallback to final/
    vec_norm_path = model_path.parent / "vec_normalize.pkl"
    if not vec_norm_path.exists():
        vec_norm_path = base_dir / "final" / "vec_normalize.pkl"

    if not vec_norm_path.exists():
        raise FileNotFoundError(f"VecNormalize stats not found at: {vec_norm_path}")

    return model_path, vec_norm_path


def sample_random_action(action_space: gym.Space[Any], rng: np.random.Generator) -> np.ndarray:
    """Type-safe random action sampler for both Discrete and Box spaces."""
    if isinstance(action_space, gym.spaces.Discrete):
        return np.array([rng.integers(0, int(action_space.n))])
    return np.array([action_space.sample()])


def evaluate_policy_episodes(
    vec_env: VecEnv,
    n_episodes: int,
    seed: int,
    model: Optional[PPO] = None,
) -> Dict[str, Any]:
    """Runs evaluation episodes for either a trained PPO model or a random agent."""
    expert_rewards: List[float] = []
    active_rewards: List[float] = []
    lengths: List[int] = []
    successes: List[bool] = []
    landed_outside: List[bool] = []
    crashes: List[bool] = []
    timeouts: List[bool] = []
    distances: List[float] = []
    component_totals: Dict[str, List[float]] = {}

    action_rng = np.random.default_rng(seed)

    for ep in range(n_episodes):
        vec_env.seed(seed + ep)
        obs = vec_env.reset()
        done = False
        ep_len = 0

        while not done:
            if model is not None:
                assert isinstance(obs, (np.ndarray, dict))
                action, _ = model.predict(obs, deterministic=True)
            else:
                action = sample_random_action(vec_env.action_space, action_rng)

            obs, _, dones, infos = vec_env.step(action)
            ep_len += 1
            done = bool(dones[0])

            if done:
                info = infos[0]
                expert_rewards.append(float(info.get("episode_expert_reward", 0.0)))
                active_rewards.append(float(info.get("episode_active_reward", 0.0)))
                lengths.append(ep_len)
                successes.append(bool(info.get("is_success", False)))
                landed_outside.append(bool(info.get("landed_outside", False)))
                crashes.append(bool(info.get("is_crash", False)))
                timeouts.append(bool(info.get("is_timeout", False)))
                distances.append(float(info.get("final_distance", 0.0)))

                comp_sum = info.get("reward_components_sum", {})
                for k, v in comp_sum.items():
                    component_totals.setdefault(k, []).append(float(v))

    mean_components = {k: float(np.mean(vals)) for k, vals in component_totals.items()}

    return {
        "mean_reward": float(np.mean(expert_rewards)),
        "std_reward": float(np.std(expert_rewards)),
        "mean_active_reward": float(np.mean(active_rewards)),
        "std_active_reward": float(np.std(active_rewards)),
        "mean_length": float(np.mean(lengths)),
        "success_rate": float(np.mean(successes) * 100.0),
        "landed_outside_rate": float(np.mean(landed_outside) * 100.0),
        "crash_rate": float(np.mean(crashes) * 100.0),
        "timeout_rate": float(np.mean(timeouts) * 100.0),
        "mean_final_distance": float(np.mean(distances)),
        "reward_components_mean": mean_components,
    }


def record_agent_video(
    env_config: Dict[str, Any],
    vec_norm_path: Path,
    video_dir: Path,
    prefix: str,
    n_episodes: int,
    seed: int,
    model: Optional[PPO] = None,
) -> None:
    """Records MP4 video of the agent acting in the environment with wind HUD."""
    vec_env = build_vec_env(
        env_config,
        seed=seed,
        is_eval=True,
        render_mode="rgb_array",
        vec_norm_path=vec_norm_path,
    )

    max_video_length = 1000 * n_episodes
    recorder = VecVideoRecorder(
        vec_env,
        str(video_dir),
        record_video_trigger=lambda step: step == 0,
        video_length=max_video_length,
        name_prefix=prefix,
    )

    action_rng = np.random.default_rng(seed)
    recorder.seed(seed)
    obs = recorder.reset()
    episodes_done = 0

    for _ in range(max_video_length):
        if model is not None:
            assert isinstance(obs, (np.ndarray, dict))
            action, _ = model.predict(obs, deterministic=True)
        else:
            action = sample_random_action(recorder.action_space, action_rng)

        obs, _, dones, _ = recorder.step(action)
        if dones[0]:
            episodes_done += 1
            if episodes_done >= n_episodes:
                break

    recorder.close()


def print_comparison_table(
    ppo_metrics: Dict[str, float],
    rnd_metrics: Dict[str, float],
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
        f"{rnd_metrics['mean_length']:>15.3f}"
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

    checkpoint = eval_cfg.get("checkpoint", "best")
    n_episodes = eval_cfg.get("n_episodes", 50)
    eval_seed = eval_cfg.get("seed", 99999)
    record_video = eval_cfg.get("record_video", True)
    video_episodes = eval_cfg.get("video_episodes", 3)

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
    ppo_metrics = evaluate_policy_episodes(
        eval_env, n_episodes, seed=eval_seed, model=model
    )

    print(f"Evaluating Random Agent ({n_episodes} episodes on identical seeds)...")
    rnd_metrics = evaluate_policy_episodes(
        eval_env, n_episodes, seed=eval_seed, model=None
    )

    eval_env.close()

    print_comparison_table(ppo_metrics, rnd_metrics)

    results_dir = Path("results") / exp_name
    results_dir.mkdir(parents=True, exist_ok=True)
    report_path = results_dir / "pilot_evaluation.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(
            {"ppo_expert": ppo_metrics, "random_agent": rnd_metrics},
            f,
            indent=4,
        )
    print(f"Saved evaluation metrics to: {report_path}")

    if record_video:
        video_dir = results_dir / "videos"
        video_dir.mkdir(parents=True, exist_ok=True)
        print(f"Recording videos ({video_episodes} episodes each) to {video_dir}...")

        record_agent_video(
            config["env"],
            vec_norm_path,
            video_dir,
            prefix=f"ppo_{checkpoint}",
            n_episodes=video_episodes,
            seed=eval_seed,
            model=model,
        )
        record_agent_video(
            config["env"],
            vec_norm_path,
            video_dir,
            prefix="random_baseline",
            n_episodes=video_episodes,
            seed=eval_seed,
            model=None,
        )
        print(f"Videos saved in: {video_dir}")


if __name__ == "__main__":
    main()
