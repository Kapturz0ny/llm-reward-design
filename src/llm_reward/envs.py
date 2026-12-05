import math
from typing import Any, Callable, Dict, Optional
from pathlib import Path

import gymnasium as gym
import numpy as np
import pygame
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecEnv, VecNormalize


class LunarLanderMetricsWrapper(gym.Wrapper):
    """Tracks expert reward, landing outcomes, and renders a wind HUD overlay."""

    HELIPAD_X_LIMIT = 0.2  # In LunarLander-v3, flags are located at x = +/- 0.2

    def __init__(self, env: gym.Env) -> None:
        super().__init__(env)
        self._episode_expert_reward = 0.0
        self._font: Optional[pygame.font.Font] = None

    def reset(self, **kwargs: Any) -> tuple[Any, Dict[str, Any]]:
        self._episode_expert_reward = 0.0
        return self.env.reset(**kwargs)

    def step(self, action: Any) -> tuple[Any, float, bool, bool, Dict[str, Any]]:
        obs, reward, terminated, truncated, info = self.env.step(action)
        step_reward = float(reward)
        self._episode_expert_reward += step_reward

        info["step_expert_reward"] = step_reward

        if terminated or truncated:
            x_pos, y_pos = float(obs[0]), float(obs[1])
            final_distance = float(np.hypot(x_pos, y_pos))

            is_safe_stop = bool(terminated and step_reward >= 80.0)
            is_crash = bool(terminated and step_reward <= -80.0)
            within_helipad = abs(x_pos) <= self.HELIPAD_X_LIMIT

            info["is_success"] = bool(is_safe_stop and within_helipad)
            info["landed_outside"] = bool(is_safe_stop and not within_helipad)
            info["is_crash"] = is_crash
            info["is_timeout"] = bool(truncated and not terminated)
            info["final_distance"] = final_distance
            info["episode_expert_reward"] = self._episode_expert_reward

        return obs, step_reward, terminated, truncated, info

    def _get_current_wind(self) -> tuple[float, float, float, float]:
        """Extracts exact wind force and turbulence torque from LunarLander internals."""
        unwrapped = self.env.unwrapped
        if not getattr(unwrapped, "enable_wind", False):
            return 0.0, 0.0, 1.0, 1.0

        wind_power = float(getattr(unwrapped, "wind_power", 15.0))
        turb_power = float(getattr(unwrapped, "turbulence_power", 1.5))
        wind_idx = int(getattr(unwrapped, "wind_idx", 0))
        torque_idx = int(getattr(unwrapped, "torque_idx", 0))

        wind_mag = (
            math.tanh(math.sin(0.02 * wind_idx) + math.sin(math.pi * 0.01 * wind_idx))
            * wind_power
        )
        torque_mag = (
            math.tanh(math.sin(0.02 * torque_idx) + math.sin(math.pi * 0.01 * torque_idx))
            * turb_power
        )
        return wind_mag, torque_mag, wind_power, turb_power

    def render(self) -> Any:
        frame = self.env.render()
        if not isinstance(frame, np.ndarray):
            return frame

        # Draw Wind & Turbulence HUD directly onto the RGB frame using Pygame surface
        if not pygame.font.get_init():
            pygame.font.init()
        if self._font is None:
            self._font = pygame.font.SysFont("monospace", 15, bold=True)

        # Pygame expects (width, height, 3), gymnasium returns (height, width, 3)
        surface = pygame.surfarray.make_surface(np.transpose(frame, (1, 0, 2)))
        wind_mag, torque_mag, max_wind, _ = self._get_current_wind()

        # Draw semi-transparent background box at top-left
        hud_rect = pygame.Rect(10, 10, 260, 70)
        pygame.draw.rect(surface, (20, 20, 30), hud_rect, border_radius=6)
        pygame.draw.rect(surface, (100, 100, 120), hud_rect, width=1, border_radius=6)

        # Text labels
        direction_arrow = ">>>" if wind_mag > 0.5 else ("<<<" if wind_mag < -0.5 else "---")
        wind_text = f"Wind: {wind_mag:+6.2f} N  {direction_arrow}"
        turb_text = f"Turb: {torque_mag:+6.2f} Nm"

        text_surf_1 = self._font.render(wind_text, True, (255, 220, 100))
        text_surf_2 = self._font.render(turb_text, True, (150, 220, 255))
        surface.blit(text_surf_1, (20, 16))
        surface.blit(text_surf_2, (20, 36))

        # Visual gauge bar for wind direction and magnitude
        bar_center_x = 140
        bar_y = 63
        max_bar_half_width = 100
        pygame.draw.line(
            surface,
            (80, 80, 90),
            (bar_center_x - max_bar_half_width, bar_y),
            (bar_center_x + max_bar_half_width, bar_y),
            4,
        )
        fill_width = int((wind_mag / max(max_wind, 1e-5)) * max_bar_half_width)
        bar_color = (255, 100, 100) if abs(wind_mag) > 0.6 * max_wind else (80, 220, 120)
        pygame.draw.line(
            surface,
            bar_color,
            (bar_center_x, bar_y),
            (bar_center_x + fill_width, bar_y),
            6,
        )
        # Center tick mark
        pygame.draw.line(
            surface,
            (255, 255, 255),
            (bar_center_x, bar_y - 5),
            (bar_center_x, bar_y + 5),
            2,
        )

        return np.transpose(pygame.surfarray.array3d(surface), (1, 0, 2))


def make_env(
    env_id: str,
    rank: int,
    seed: int,
    env_kwargs: Dict[str, Any],
    render_mode: Optional[str] = None,
) -> Callable[[], gym.Env]:
    """Utility function for multiprocessed env creation with proper seeding."""

    def _init() -> gym.Env:
        env = gym.make(env_id, render_mode=render_mode, **env_kwargs)
        if "LunarLander" in env_id:
            env = LunarLanderMetricsWrapper(env)

        info_keys = (
            "is_success",
            "landed_outside",
            "is_crash",
            "is_timeout",
            "final_distance",
            "episode_expert_reward",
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
    """Creates a vectorized and normalized environment (loads stats if vec_norm_path is given)."""
    env_id = env_config["id"]
    n_envs = 1 if is_eval else env_config.get("n_envs", 1)
    env_kwargs = env_config.get("kwargs", {})

    base_seed = seed + 10_000 if is_eval else seed

    env_fns = [
        make_env(env_id, i, base_seed, env_kwargs, render_mode=render_mode)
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