import unittest
from statistics import mean, pstdev

from llm_reward.envs import build_vec_env
from llm_reward.runner import evaluate_policy_episodes


class EpisodeRecordTests(unittest.TestCase):
    def test_seeded_records_reproduce_summary(self) -> None:
        seed = 420
        count = 3
        env = build_vec_env(
            {"id": "LunarLander-v3", "kwargs": {"enable_wind": True}}, seed, is_eval=True,
        )
        self.addCleanup(env.close)
        first = evaluate_policy_episodes(env, count, seed, include_episodes=True)
        repeated = evaluate_policy_episodes(env, count, seed, include_episodes=True)
        self.assertEqual(first, repeated)

        episodes = first.pop("episodes")
        self.assertEqual(first, evaluate_policy_episodes(env, count, seed))
        self.assertEqual([ep["seed"] for ep in episodes], list(range(seed, seed + count)))
        replay = evaluate_policy_episodes(env, 1, episodes[-1]["seed"], include_episodes=True)
        self.assertEqual(replay["episodes"][0], episodes[-1])
        self.assertAlmostEqual(first["std_reward"], pstdev(ep["expert_reward"] for ep in episodes))
        for field, summary, scale in (
            ("expert_reward", "mean_reward", 1),
            ("length", "mean_length", 1),
            ("final_distance", "mean_final_distance", 1),
            ("is_success", "success_rate", 100),
            ("landed_outside", "landed_outside_rate", 100),
            ("is_crash", "crash_rate", 100),
            ("is_timeout", "timeout_rate", 100),
        ):
            with self.subTest(field=field):
                self.assertAlmostEqual(first[summary], scale * mean(ep[field] for ep in episodes))
