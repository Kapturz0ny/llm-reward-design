import json
import math
import traceback
from hashlib import sha256
from pathlib import Path
from types import ModuleType
from typing import Any, Callable, Dict, Optional, cast

import gymnasium as gym
import numpy as np

RewardFnType = Callable[[np.ndarray, Any, np.ndarray, bool, bool], Dict[str, float]]
GENERATED_REWARD_TYPES = ("text2reward", "eureka")
VALID_REWARD_TYPES = ("expert", "sparse", *GENERATED_REWARD_TYPES)


def verified_code(
    path: Path, method: str, prompt_hash: str | None = None,
    *, legacy_prompt: dict[str, Any] | None = None,
) -> str:
    """Cached scores apply only to the exact reward accepted for that prompt."""
    log = json.loads((path.parent / "generation_log.json").read_bytes())
    code = path.read_bytes()
    expected = log.get("code_sha256")
    prompt_matches = prompt_hash is None or log.get("prompt_sha256") == prompt_hash
    if method == "text2reward" and "code_sha256" not in log and "prompt_sha256" not in log:
        # Earlier Text2Reward runs saved the successful attempt without a digest.
        accepted = log["history"][-1]
        if (
            accepted["is_valid"] and "code_sha256" not in accepted
            and accepted["code_file"] == f"attempt_{len(log['history'])}_reward.py"
            and log["total_attempts"] == len(log["history"])
        ):
            if legacy_prompt is not None:
                prompt_matches = legacy_prompt.items() <= log.items()
            expected = sha256((path.parent / accepted["code_file"]).read_bytes()).hexdigest()
    if (
        log["method"] != method or not log.get("is_valid", True)
        or expected != sha256(code).hexdigest()
        or not prompt_matches
    ):
        raise ValueError(f"Cached reward or prompt differs from its generation log: {path}")
    return code.decode("utf-8")


def load_reward_fn(
    file_path: Path, fn_name: str = "compute_reward", *, reviewed_source: bytes | None = None,
) -> RewardFnType:
    """Execute trusted Python source without consulting a potentially stale bytecode cache."""
    source = file_path.read_bytes() if reviewed_source is None else reviewed_source
    module = ModuleType("generated_reward_module")
    module.__file__ = str(file_path)
    exec(compile(source, str(file_path), "exec"), module.__dict__)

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
    *,
    seed: int,
    n_test_steps: int = 20,
) -> tuple[bool, Optional[str]]:
    """Pre-training sanity check for generated reward functions (including terminal states)."""
    env = gym.make(env_id, **env_kwargs)
    try:
        env.action_space.seed(seed)
        prev_obs, _ = env.reset(seed=seed)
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
    """Replace the training signal while preserving the original task metrics."""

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
        if reward_type in GENERATED_REWARD_TYPES and reward_fn is None:
            raise ValueError(f"reward_fn is required when reward_type='{reward_type}'.")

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

        else:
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
