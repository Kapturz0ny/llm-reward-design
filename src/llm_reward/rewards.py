import importlib.util
import math
import traceback
from pathlib import Path
from typing import Any, Callable, Dict, Optional, cast
import sys

import gymnasium as gym
import numpy as np

RewardFnType = Callable[[np.ndarray, Any, np.ndarray, bool, bool], Dict[str, float]]
VALID_REWARD_TYPES = ("expert", "sparse", "text2reward")


def load_reward_fn(file_path: Path, fn_name: str = "compute_reward") -> RewardFnType:
    """Dynamically loads a Python reward function from a file path."""
    if not file_path.exists():
        raise FileNotFoundError(f"Reward file not found: {file_path}")

    spec = importlib.util.spec_from_file_location("generated_reward_module", file_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module specification from: {file_path}")

    module = importlib.util.module_from_spec(spec)
    prev_dont_write = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = prev_dont_write

    fn = getattr(module, fn_name, None)
    if not callable(fn):
        raise AttributeError(
            f"Callable '{fn_name}' not found in {file_path}. "
            f"Expected: def {fn_name}(prev_obs, action, obs, terminated, truncated):"
        )

    return cast(RewardFnType, fn)


def _check_components(components: Any, context: str) -> None:
    """Raises an error if components is not a valid dict of finite floats."""
    if not isinstance(components, dict) or not components:
        raise TypeError(
            f"[{context}] Must return non-empty dict[str, float], got {type(components).__name__}."
        )

    for key, val in components.items():
        if not isinstance(key, str):
            raise TypeError(f"[{context}] Component key must be str, got {type(key).__name__}.")
        f_val = float(val)
        if not math.isfinite(f_val):
            raise ValueError(f"[{context}] Component '{key}' is non-finite ({f_val}).")


def validate_reward_fn(
    reward_fn: RewardFnType,
    env_id: str,
    env_kwargs: Dict[str, Any],
    n_test_steps: int = 20,
) -> tuple[bool, Optional[str]]:
    """Pre-training sanity check for generated reward functions (including terminal states)."""
    env = gym.make(env_id, **env_kwargs)
    try:
        prev_obs, _ = env.reset(seed=123)
        prev_obs = np.asarray(prev_obs, dtype=np.float32)

        for step_idx in range(n_test_steps):
            action = env.action_space.sample()
            obs, _, terminated, truncated, _ = env.step(action)
            obs_arr = np.asarray(obs, dtype=np.float32)

            comp = reward_fn(prev_obs, action, obs_arr, bool(terminated), bool(truncated))
            _check_components(comp, context=f"step={step_idx}")

            prev_obs = obs_arr
            if terminated or truncated:
                prev_obs, _ = env.reset()
                prev_obs = np.asarray(prev_obs, dtype=np.float32)

        # Explicitly verify terminal and timeout edge cases
        action = env.action_space.sample()
        obs_arr = np.asarray(env.step(action)[0], dtype=np.float32)
        _check_components(reward_fn(prev_obs, action, obs_arr, True, False), "terminated=True")
        _check_components(reward_fn(prev_obs, action, obs_arr, False, True), "truncated=True")

    except Exception:
        return False, traceback.format_exc()
    finally:
        env.close()

    return True, None


class RewardWrapper(gym.Wrapper):
    """Unified wrapper supporting diffrent reward types."""

    def __init__(
        self,
        env: gym.Env,
        reward_type: str = "expert",
        reward_fn: Optional[RewardFnType] = None,
    ) -> None:
        super().__init__(env)
        if reward_type not in VALID_REWARD_TYPES:
            raise ValueError(
                f"Unknown reward_type '{reward_type}'. Must be one of {VALID_REWARD_TYPES}."
            )
        if reward_type == "text2reward" and reward_fn is None:
            raise ValueError("reward_fn is required when reward_type='text2reward'.")

        self.reward_type = reward_type
        self.reward_fn = reward_fn

        self._prev_obs: np.ndarray = np.array([], dtype=np.float32)
        self._goal_achieved = False
        self._ep_active_reward = 0.0
        self._ep_components: Dict[str, float] = {}

    def reset(self, **kwargs: Any) -> tuple[Any, Dict[str, Any]]:
        obs, info = self.env.reset(**kwargs)
        self._prev_obs = np.asarray(obs, dtype=np.float32).copy()
        self._goal_achieved = False
        self._ep_active_reward = 0.0
        self._ep_components = {}
        return obs, info

    def step(self, action: Any) -> tuple[Any, float, bool, bool, Dict[str, Any]]:
        obs, expert_reward, terminated, truncated, info = self.env.step(action)
        obs_arr = np.asarray(obs, dtype=np.float32)

        if self.reward_type == "expert":
            active_reward = float(expert_reward)
            components = {"expert_total": active_reward}

        elif self.reward_type == "sparse":
            if bool(info.get("is_success", False)) and not self._goal_achieved:
                active_reward = 1.0
                self._goal_achieved = True
            else:
                active_reward = 0.0
            components = {"sparse_goal": active_reward}

        else:  # "text2reward"
            assert self.reward_fn is not None
            raw = self.reward_fn(
                self._prev_obs, action, obs_arr, bool(terminated), bool(truncated)
            )
            components = {k: float(v) for k, v in raw.items()}
            active_reward = float(sum(components.values()))

        self._prev_obs = obs_arr.copy()
        self._ep_active_reward += active_reward
        for k, v in components.items():
            self._ep_components[k] = self._ep_components.get(k, 0.0) + v

        if terminated or truncated:
            info["episode_active_reward"] = self._ep_active_reward
            info["reward_components_sum"] = dict(self._ep_components)

        return obs, active_reward, terminated, truncated, info
