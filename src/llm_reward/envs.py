import math
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import gymnasium as gym
import numpy as np
import pygame
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecEnv, VecNormalize

from llm_reward.rewards import GENERATED_REWARD_TYPES, RewardWrapper, load_reward_fn, validate_reward_fn
from llm_reward.seeds import TRAINING_EVAL_OFFSET


def _draw_wind_hud(frame: np.ndarray, unwrapped_env: Any) -> np.ndarray:
    """Renders a compact Wind & Turbulence HUD overlay on the top-left of an RGB frame."""
    if not getattr(unwrapped_env, "enable_wind", False):
        return frame

    if not pygame.font.get_init():
        pygame.font.init()
    font = pygame.font.SysFont("monospace", 15, bold=True)

    w_pow = float(getattr(unwrapped_env, "wind_power", 15.0))
    t_pow = float(getattr(unwrapped_env, "turbulence_power", 1.5))
    w_idx = int(getattr(unwrapped_env, "wind_idx", 0))
    t_idx = int(getattr(unwrapped_env, "torque_idx", 0))

    wind = math.tanh(math.sin(0.02 * w_idx) + math.sin(math.pi * 0.01 * w_idx)) * w_pow
    turb = math.tanh(math.sin(0.02 * t_idx) + math.sin(math.pi * 0.01 * t_idx)) * t_pow

    surface = pygame.surfarray.make_surface(np.transpose(frame, (1, 0, 2)))
    pygame.draw.rect(surface, (20, 20, 30), pygame.Rect(10, 10, 250, 65), border_radius=6)

    arrow = ">>>" if wind > 0.5 else ("<<<" if wind < -0.5 else "---")
    surface.blit(font.render(f"Wind: {wind:+6.2f} N {arrow}", True, (255, 220, 100)), (18, 15))
    surface.blit(font.render(f"Turb: {turb:+6.2f} Nm", True, (150, 220, 255)), (18, 35))

    # Gauge bar
    cx, by = 135, 60
    fill = int((wind / max(w_pow, 1e-5)) * 95)
    pygame.draw.line(surface, (80, 80, 90), (cx - 95, by), (cx + 95, by), 4)
    pygame.draw.line(surface, (255, 100, 100), (cx, by), (cx + fill, by), 6)
    pygame.draw.line(surface, (255, 255, 255), (cx, by - 4), (cx, by + 4), 2)

    return np.transpose(pygame.surfarray.array3d(surface), (1, 0, 2))


class LunarLanderMetricsWrapper(gym.Wrapper):
    """Tracks expert reward, landing outcomes, and renders the wind HUD overlay."""

    # The flags are at ±0.2 in observation coordinates. Gym returns float32.
    HELIPAD_X_LIMIT = float(np.float32(0.2))

    def __init__(self, env: gym.Env) -> None:
        super().__init__(env)
        self._episode_expert_reward = 0.0

    def reset(self, **kwargs: Any) -> tuple[Any, Dict[str, Any]]:
        self._episode_expert_reward = 0.0
        return self.env.reset(**kwargs)

    def step(self, action: Any) -> tuple[Any, float, bool, bool, Dict[str, Any]]:
        obs, reward, terminated, truncated, info = self.env.step(action)
        step_reward = float(reward)
        self._episode_expert_reward += step_reward

        if terminated or truncated:
            x_pos, y_pos = float(obs[0]), float(obs[1])
            is_safe_stop = bool(terminated and step_reward >= 80.0)
            within_helipad = abs(x_pos) <= self.HELIPAD_X_LIMIT
            both_legs_grounded = bool(obs[6] and obs[7])

            info["is_success"] = is_safe_stop and within_helipad and both_legs_grounded
            info["landed_outside"] = bool(is_safe_stop and not within_helipad)
            info["is_crash"] = bool(terminated and step_reward <= -80.0)
            info["is_timeout"] = bool(truncated and not terminated)
            info["final_distance"] = float(np.hypot(x_pos, y_pos))
            info["episode_expert_reward"] = self._episode_expert_reward

        return obs, step_reward, terminated, truncated, info

    def render(self) -> Any:
        frame = self.env.render()
        if isinstance(frame, np.ndarray):
            return _draw_wind_hud(frame, self.env.unwrapped)
        return frame


def make_env(
    env_id: str,
    rank: int,
    seed: int,
    env_kwargs: Dict[str, Any],
    reward_type: str = "expert",
    reward_file: Optional[Path] = None,
    render_mode: Optional[str] = None,
) -> Callable[[], gym.Env]:
    """Utility function for multiprocessed env creation with proper seeding and reward wrapping."""

    def _init() -> gym.Env:
        env = gym.make(env_id, render_mode=render_mode, **env_kwargs)
        if "LunarLander" in env_id:
            env = LunarLanderMetricsWrapper(env)

        reward_fn = (
            load_reward_fn(reward_file)
            if reward_type in GENERATED_REWARD_TYPES and reward_file is not None
            else None
        )
        env = RewardWrapper(env, reward_type=reward_type, reward_fn=reward_fn)

        info_keys = (
            "is_success",
            "landed_outside",
            "is_crash",
            "is_timeout",
            "final_distance",
            "episode_expert_reward",
            "episode_active_reward",
            "reward_components_sum",
        )
        env = Monitor(env, info_keywords=info_keys)
        env.reset(seed=seed + rank)
        return env

    return _init


def build_vec_env(
    env_config: Dict[str, Any],
    seed: int,
    is_eval: bool = False,
    render_mode: Optional[str] = None,
    vec_norm_path: Optional[Path] = None,
) -> VecNormalize:
    """Creates a vectorized and normalized environment with pre-validated reward configuration."""
    env_id = env_config["id"]
    n_envs = 1 if is_eval else env_config.get("n_envs", 1)
    env_kwargs = env_config.get("kwargs", {})
    reward_type = env_config.get("reward_type", "expert")
    reward_file_str = env_config.get("reward_file")
    reward_file = Path(reward_file_str) if reward_file_str else None

    if reward_type in GENERATED_REWARD_TYPES and not is_eval:
        if reward_file is None:
            raise ValueError(f"env.reward_file is required when env.reward_type='{reward_type}'.")
        reward_fn = load_reward_fn(reward_file)
        is_valid, error_msg = validate_reward_fn(reward_fn, env_id, env_kwargs, seed=seed)
        if not is_valid:
            raise RuntimeError(f"Reward validation failed for {reward_file}:\n{error_msg}")

    base_seed = seed + TRAINING_EVAL_OFFSET if is_eval else seed
    env_fns = [
        make_env(
            env_id=env_id,
            rank=i,
            seed=base_seed,
            env_kwargs=env_kwargs,
            reward_type=reward_type,
            reward_file=reward_file,
            render_mode=render_mode,
        )
        for i in range(n_envs)
    ]
    vec_cls = DummyVecEnv if n_envs == 1 else SubprocVecEnv
    vec_env: VecEnv = vec_cls(env_fns)

    if vec_norm_path is not None:
        vec_norm = VecNormalize.load(str(vec_norm_path), vec_env)
        vec_norm.training = not is_eval
        vec_norm.norm_reward = False if is_eval else env_config.get("norm_reward", False)
        return vec_norm

    return VecNormalize(
        vec_env,
        training=not is_eval,
        norm_obs=env_config.get("norm_obs", True),
        norm_reward=False if is_eval else env_config.get("norm_reward", False),
    )
