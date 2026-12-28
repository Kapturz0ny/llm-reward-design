from contextlib import closing
from pathlib import Path
from statistics import mean, pstdev
from unittest.mock import Mock, call, patch

import pytest
from gymnasium.spaces import Discrete

from llm_reward.envs import build_vec_env
from llm_reward.runner import evaluate_policy_episodes, record_agent_video


def test_video_reseeds_each_episode_and_random_policy(tmp_path: Path) -> None:
    with (
        patch("llm_reward.runner.build_vec_env"),
        patch("llm_reward.runner.VecVideoRecorder") as recorder,
    ):
        video = recorder.return_value
        video.action_space = Discrete(4)
        video.step.return_value = (None, None, [True], [{}])
        current = tmp_path / "demo-step-0-to-step-3000.mp4"
        current.touch()
        (tmp_path / "demo-step-0-to-step-5000.mp4").touch()
        video.video_path = str(current)
        path = record_agent_video({}, None, tmp_path, "demo", n_episodes=3, seed=420)

    assert path == current
    seeds = range(420, 423)
    assert video.seed.call_args_list == [call(seed) for seed in seeds]
    assert [int(step.args[0][0]) for step in video.step.call_args_list] == [
        int(Discrete(4, seed=seed).sample()) for seed in seeds
    ]
    video.close.assert_called_once()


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


def test_component_absent_in_one_episode_counts_as_zero() -> None:
    env = Mock()
    env.step.side_effect = [
        (None, None, [True], [{"reward_components_sum": {"end": 10}}]),
        (None, None, [True], [{"reward_components_sum": {"limit": -2}}]),
    ]
    components = evaluate_policy_episodes(env, 2, 555)["reward_components_stats"]
    assert components["end"]["mean"] == 5
    assert components["limit"]["mean"] == -1
