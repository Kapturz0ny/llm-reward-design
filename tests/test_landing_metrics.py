import unittest
from unittest.mock import Mock

import gymnasium as gym
import numpy as np
from gymnasium.envs.box2d.lunar_lander import SCALE, VIEWPORT_W

from llm_reward.envs import LunarLanderMetricsWrapper
from llm_reward.rewards import RewardWrapper


class LunarLanderMetricsTests(unittest.TestCase):
    def test_pad_limit_matches_environment_flags(self) -> None:
        env = gym.make("LunarLander-v3")
        self.addCleanup(env.close)
        env.reset(seed=42)
        half_width = VIEWPORT_W / SCALE / 2
        flag_positions = (env.unwrapped.helipad_x1, env.unwrapped.helipad_x2)
        normalized = [np.float32((x - half_width) / half_width) for x in flag_positions]
        limit = LunarLanderMetricsWrapper.HELIPAD_X_LIMIT
        self.assertEqual(normalized, [-limit, limit])

    def test_terminal_outcomes_and_sparse_reward(self) -> None:
        outside = np.nextafter(np.float32(0.2), np.float32(1))
        # A safe stop on one leg inside the pad has no matching outcome flag.
        cases = [
            (0.0, (1, 1), 100.0, (True, False), {"is_success"}),
            (-0.2, (1, 1), 100.0, (True, False), {"is_success"}),
            (0.2, (1, 1), 100.0, (True, False), {"is_success"}),
            (outside, (1, 1), 100.0, (True, False), {"landed_outside"}),
            (0.0, (1, 0), 100.0, (True, False), set()),
            (0.0, (0, 1), 100.0, (True, False), set()),
            (0.0, (1, 1), -100.0, (True, False), {"is_crash"}),
            (0.0, (1, 1), 0.0, (False, True), {"is_timeout"}),
        ]
        keys = ("is_success", "landed_outside", "is_crash", "is_timeout")
        for x, legs, expert_reward, flags, expected in cases:
            with self.subTest(x=x, legs=legs, reward=expert_reward, flags=flags):
                obs = np.array([x, 0, 0, 0, 0, 0, *legs], dtype=np.float32)
                base = Mock(spec=gym.Env)
                base.reset.return_value = (np.zeros_like(obs), {})
                base.step.return_value = (obs, expert_reward, *flags, {})
                env = RewardWrapper(LunarLanderMetricsWrapper(base), reward_type="sparse")
                env.reset()
                _, sparse_reward, _, _, info = env.step(0)
                self.assertEqual({key for key in keys if info[key]}, expected)
                self.assertEqual(sparse_reward, float("is_success" in expected))
                self.assertEqual(info["episode_expert_reward"], expert_reward)
