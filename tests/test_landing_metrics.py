from unittest.mock import Mock

import gymnasium as gym
import numpy as np
import pytest
from gymnasium.envs.box2d.lunar_lander import SCALE, VIEWPORT_W

from llm_reward.envs import LunarLanderMetricsWrapper
from llm_reward.rewards import RewardWrapper


def test_pad_limit_matches_environment_flags() -> None:
    with gym.make("LunarLander-v3") as env:
        env.reset(seed=42)
        half_width = VIEWPORT_W / SCALE / 2
        flag_positions = (env.unwrapped.helipad_x1, env.unwrapped.helipad_x2)
        normalized = [np.float32((x - half_width) / half_width) for x in flag_positions]
        limit = LunarLanderMetricsWrapper.HELIPAD_X_LIMIT
        assert normalized == [-limit, limit]


@pytest.mark.parametrize(
    "x, legs, expert_reward, flags, expected",
    [
        (0.0, (1, 1), 100.0, (True, False), {"is_success"}),
        (-0.2, (1, 1), 100.0, (True, False), {"is_success"}),
        (0.2, (1, 1), 100.0, (True, False), {"is_success"}),
        (np.nextafter(np.float32(0.2), np.float32(1)), (1, 1), 100.0, (True, False), {"landed_outside"}),
        # A safe stop on one leg inside the pad has no matching outcome flag.
        (0.0, (1, 0), 100.0, (True, False), set()),
        (0.0, (0, 1), 100.0, (True, False), set()),
        (0.0, (1, 1), -100.0, (True, False), {"is_crash"}),
        (0.0, (1, 1), 0.0, (False, True), {"is_timeout"}),
    ],
)
def test_terminal_outcomes_and_sparse_reward(
    x: float, legs: tuple[int, int], expert_reward: float, flags: tuple[bool, bool], expected: set[str],
) -> None:
    keys = ("is_success", "landed_outside", "is_crash", "is_timeout")
    obs = np.array([x, 0, 0, 0, 0, 0, *legs], dtype=np.float32)
    base = Mock(spec=gym.Env)
    base.reset.return_value = (np.zeros_like(obs), {})
    base.step.return_value = (obs, expert_reward, *flags, {})
    env = RewardWrapper(LunarLanderMetricsWrapper(base), reward_type="sparse")
    env.reset()
    _, sparse_reward, _, _, info = env.step(0)
    assert {key for key in keys if info[key]} == expected
    assert sparse_reward == float("is_success" in expected)
    assert info["episode_expert_reward"] == expert_reward
