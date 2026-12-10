import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.vec_env import VecEnv, VecVideoRecorder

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


def sample_random_action(
    action_space: gym.Space[Any],
    rng: np.random.Generator,
) -> np.ndarray:
    """Type-safe random action sampler for both Discrete and Box spaces."""
    if isinstance(action_space, gym.spaces.Discrete):
        return np.array([rng.integers(0, int(action_space.n))])
    return np.array([action_space.sample()])


def train_ppo_agent(
    env_config: Dict[str, Any],
    ppo_config: Dict[str, Any],
    seed: int,
    total_timesteps: int,
    eval_freq: int,
    n_eval_episodes: int,
    models_dir: Path,
    results_dir: Path,
    checkpoint: str = "best",
) -> tuple[Path, Path]:
    """
    Trains a PPO agent from scratch and returns paths to (model_zip, vec_normalize_pkl).
    """
    set_random_seed(seed)
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    train_env = build_vec_env(env_config, seed=seed, is_eval=False)
    eval_env = build_vec_env(env_config, seed=seed, is_eval=True)

    n_envs = env_config.get("n_envs", 1)
    adjusted_eval_freq = max(eval_freq // n_envs, 1)

    best_dir = models_dir / "best"
    save_vec_norm_cb = SaveVecNormalizeCallback(save_path=best_dir / "vec_normalize.pkl")

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=str(best_dir),
        log_path=str(results_dir / "eval_logs"),
        eval_freq=adjusted_eval_freq,
        n_eval_episodes=n_eval_episodes,
        deterministic=True,
        render=False,
        callback_on_new_best=save_vec_norm_cb,
    )

    model = PPO(
        env=train_env,
        seed=seed,
        tensorboard_log=str(results_dir / "tb_logs"),
        **ppo_config,
    )

    model.learn(
        total_timesteps=total_timesteps,
        callback=eval_callback,
        progress_bar=True,
    )

    final_dir = models_dir / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    final_model_path = final_dir / "model.zip"
    final_vec_path = final_dir / "vec_normalize.pkl"
    model.save(str(final_model_path))
    train_env.save(str(final_vec_path))

    train_env.close()
    eval_env.close()

    best_model_path = best_dir / "best_model.zip"
    best_vec_path = best_dir / "vec_normalize.pkl"
    if checkpoint == "best" and best_model_path.exists() and best_vec_path.exists():
        return best_model_path, best_vec_path

    return final_model_path, final_vec_path


def evaluate_policy_episodes(
    vec_env: VecEnv,
    n_episodes: int,
    seed: int,
    model: Optional[PPO] = None,
    include_episodes: bool = False,
) -> Dict[str, Any]:
    """
    Runs deterministic evaluation episodes and computes both task metrics
    and per-component reward statistics for Eureka/Text2Reward reflection.
    """
    expert_rewards: List[float] = []
    active_rewards: List[float] = []
    lengths: List[int] = []
    successes: List[bool] = []
    landed_outside: List[bool] = []
    crashes: List[bool] = []
    timeouts: List[bool] = []
    distances: List[float] = []
    component_totals: Dict[str, List[float]] = {}

    for ep in range(n_episodes):
        episode_seed = seed + ep
        # A longer trajectory in one wind condition must not shift the next episode's actions.
        if model is None:
            vec_env.action_space.seed(episode_seed)
        vec_env.seed(episode_seed)
        obs = vec_env.reset()
        done = False
        ep_len = 0

        while not done:
            if model is not None:
                assert isinstance(obs, (np.ndarray, dict))
                action, _ = model.predict(obs, deterministic=True)
            else:
                action = np.array([vec_env.action_space.sample()])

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

    # Compute rich per-component stats (mean, std, min, max, magnitude share %)
    total_abs_mean = sum(abs(float(np.mean(vals))) for vals in component_totals.values())
    component_stats: Dict[str, Dict[str, float]] = {}
    for k, vals in component_totals.items():
        arr = np.asarray(vals, dtype=np.float64)
        mean_val = float(np.mean(arr))
        share = (abs(mean_val) / total_abs_mean * 100.0) if total_abs_mean > 1e-8 else 0.0
        component_stats[k] = {
            "mean": mean_val,
            "std": float(np.std(arr)),
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
            "abs_share_pct": float(share),
        }

    metrics: Dict[str, Any] = {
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
        "reward_components_stats": component_stats,
    }
    if include_episodes:
        metrics["episodes"] = [
            {
                "seed": seed + i,
                "expert_reward": expert_reward,
                "length": lengths[i],
                "is_success": successes[i],
                "landed_outside": landed_outside[i],
                "is_crash": crashes[i],
                "is_timeout": timeouts[i],
                "final_distance": distances[i],
            }
            for i, expert_reward in enumerate(expert_rewards)
        ]
    return metrics


def evaluate_saved_model(
    env_config: Dict[str, Any],
    model_path: Path,
    vec_norm_path: Path,
    n_episodes: int,
    seed: int,
    include_episodes: bool = False,
) -> Dict[str, Any]:
    """Loads a saved PPO model + VecNormalize stats and evaluates it on deterministic episodes."""
    eval_env = build_vec_env(
        env_config,
        seed=seed,
        is_eval=True,
        vec_norm_path=vec_norm_path,
    )
    model = PPO.load(str(model_path), env=eval_env, device="cpu")
    metrics = evaluate_policy_episodes(
        eval_env, n_episodes=n_episodes, seed=seed, model=model, include_episodes=include_episodes,
    )
    eval_env.close()
    return metrics


def record_agent_video(
    env_config: Dict[str, Any],
    vec_norm_path: Optional[Path],
    video_dir: Path,
    prefix: str,
    n_episodes: int,
    seed: int,
    model_path: Optional[Path] = None,
) -> Optional[Path]:
    """Records MP4 video of an agent (PPO or random) and returns the created MP4 file path."""
    video_dir.mkdir(parents=True, exist_ok=True)
    vec_env = build_vec_env(
        env_config,
        seed=seed,
        is_eval=True,
        render_mode="rgb_array",
        vec_norm_path=vec_norm_path,
    )
    model = PPO.load(str(model_path), env=vec_env, device="cpu") if model_path is not None else None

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
    mp4_files = sorted(video_dir.glob(f"{prefix}*.mp4"))
    return mp4_files[-1] if mp4_files else None


def format_validation_report(metrics: Dict[str, Any]) -> str:
    """Formats validation metrics and reward component statistics into an Eureka-style report."""
    lines = [
        "### Validation Performance Summary (Deterministic Rollouts):",
        f"- Task Success Rate (safe landing inside pad flags): {metrics['success_rate']:.1f}%",
        f"- Landed Safely Outside Pad Flags:                   {metrics['landed_outside_rate']:.1f}%",
        f"- Crash / Out-of-Bounds Rate:                        {metrics['crash_rate']:.1f}%",
        f"- Timeout (Hovering / 1000-step limit) Rate:         {metrics['timeout_rate']:.1f}%",
        f"- Mean Final Distance to Pad Center (0, 0):          {metrics['mean_final_distance']:.3f}",
        f"- Mean Episode Length (steps):                       {metrics['mean_length']:.1f}",
        f"- Mean Total Generated Reward per Episode:           {metrics['mean_active_reward']:.2f} +/- {metrics['std_active_reward']:.2f}",
        "",
        "### Per-Episode Reward Component Statistics (Sum over Episode):",
    ]
    comp_stats = metrics.get("reward_components_stats", {})
    for name, st in comp_stats.items():
        lines.append(
            f"- {name:<22}: mean={st['mean']:+8.2f} (std={st['std']:6.2f}, "
            f"min={st['min']:+8.2f}, max={st['max']:+8.2f}, magnitude_share={st['abs_share_pct']:5.1f}%)"
        )
    return "\n".join(lines)


def prepare_experiment_dirs(
    exp_name: str,
    overwrite: bool = False,
) -> tuple[Path, Path]:
    """
    Guards against accidentally overwriting completed experiments.
    Raises FileExistsError if models/<exp_name> or results/<exp_name> already exists
    and overwrite=False. If overwrite=True, removes existing directories cleanly.
    """
    models_dir = Path("models") / exp_name
    results_dir = Path("results") / exp_name
    existing = [d for d in (models_dir, results_dir) if d.exists()]

    if existing and not overwrite:
        dirs_str = ", ".join(str(d) for d in existing)
        raise FileExistsError(
            f"Experiment '{exp_name}' already exists ({dirs_str}).\n"
            "To avoid losing results, execution was aborted.\n"
            "Either change 'experiment_name' in your YAML config, or re-run with --overwrite."
        )

    if existing and overwrite:
        for d in existing:
            print(f"[Overwrite] Removing existing directory: {d}")
            shutil.rmtree(d)

    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    return models_dir, results_dir
