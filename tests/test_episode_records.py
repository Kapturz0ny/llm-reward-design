from contextlib import closing
from statistics import mean, pstdev

import pytest

from llm_reward.envs import build_vec_env
from llm_reward.runner import evaluate_policy_episodes


def test_seeded_records_reproduce_summary() -> None:
    seed = 420
    count = 3
    config = {"id": "LunarLander-v3", "kwargs": {"enable_wind": True}}
    with closing(build_vec_env(config, seed, is_eval=True)) as env:
        first = evaluate_policy_episodes(env, count, seed, include_episodes=True)
        repeated = evaluate_policy_episodes(env, count, seed, include_episodes=True)
        assert first == repeated

        episodes = first.pop("episodes")
        assert first == evaluate_policy_episodes(env, count, seed)
        assert [ep["seed"] for ep in episodes] == list(range(seed, seed + count))
        replay = evaluate_policy_episodes(env, 1, episodes[-1]["seed"], include_episodes=True)
        assert replay["episodes"][0] == episodes[-1]

    assert first["std_reward"] == pytest.approx(pstdev(ep["expert_reward"] for ep in episodes), abs=5e-8)
    for field, summary, scale in (
        ("expert_reward", "mean_reward", 1),
        ("length", "mean_length", 1),
        ("final_distance", "mean_final_distance", 1),
        ("is_success", "success_rate", 100),
        ("landed_outside", "landed_outside_rate", 100),
        ("is_crash", "crash_rate", 100),
        ("is_timeout", "timeout_rate", 100),
    ):
        expected = scale * mean(ep[field] for ep in episodes)
        assert first[summary] == pytest.approx(expected, abs=5e-8), summary
