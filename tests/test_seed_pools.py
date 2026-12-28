import json
from pathlib import Path
from types import ModuleType
from typing import Any
from unittest.mock import patch

import gymnasium as gym
import pytest
import yaml

from llm_reward.rewards import validate_reward_fn
from llm_reward.seeds import experiment_seed_pools
from scripts import run_t2r_loop as loop, train


def test_defaults_without_pilot() -> None:
    pools = experiment_seed_pools({"seed": 0, "env": {}})
    assert pools == {
        "training_envs": range(1),
        "training_eval_rng": range(10000, 10001),
        "reserved_validation": range(50000, 50030),
        "reserved_test": range(99999, 100049),
    }


@pytest.mark.parametrize("seed", [45, 47, 10040])
def test_adjacent_ranges_and_partial_overlaps(seed: int) -> None:
    config = {
        "seed": 42, "env": {"n_envs": 4},
        "text2reward": {"val_seed": 46, "val_episodes": 3},
        "eval": {"seed": 49, "n_episodes": 2},
    }
    assert experiment_seed_pools(config)["reserved_validation"] == range(46, 49)
    config["text2reward"]["val_seed"] = seed
    with pytest.raises(ValueError, match="Overlapping seed pools"):
        experiment_seed_pools(config)


@pytest.mark.parametrize(
    "fields",
    [
        {"seed": True}, {"seed": -1}, {"env": {"n_envs": 0}},
        {"eval": {"seed": "100"}}, {"eval": {"n_episodes": -1}},
        {"text2reward": {"val_seed": 42.5}}, {"text2reward": {"val_episodes": False}},
    ],
)
def test_rejects_invalid_seeds_and_sizes(fields: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="must be an integer"):
        experiment_seed_pools({"seed": 42, "env": {}, **fields})


@pytest.fixture
def config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    monkeypatch.chdir(tmp_path)
    return {
        "experiment_name": "run", "seed": 42,
        "env": {"id": "LunarLander-v3", "reward_type": "text2reward"},
        "total_timesteps": 32, "eval_freq": 16, "n_eval_episodes": 1, "ppo": {},
        "text2reward": {"val_seed": 100, "val_episodes": 2, "n_rounds": 1, "n_candidates": 1},
        "eval": {"seed": 101, "record_video": False},
    }


@pytest.mark.parametrize(
    ("entry", "flags"),
    [(train, []), (loop, []), (loop, ["--resume"]), (loop, ["--overwrite"])],
)
def test_overlap_stops_before_generation_or_writes(
    config: dict[str, Any], entry: ModuleType, flags: list[str],
) -> None:
    Path("run.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    previous = Path("results/run/config.yaml")
    previous.parent.mkdir(parents=True)
    previous.write_text("original", encoding="utf-8")
    with (
        patch("llm_reward.llm.generate_reward") as single_generate,
        patch.object(loop, "generate_reward") as loop_generate,
        patch.object(train, "train_ppo_agent") as single_train,
        patch.object(loop, "train_ppo_agent") as loop_train,
    ):
        with patch("sys.argv", ["script", "--config", "run.yaml", *flags]):
            with pytest.raises(ValueError, match="Overlapping seed pools"):
                entry.main()
        assert previous.read_text(encoding="utf-8") == "original"
        assert not Path("models").exists()
        for call in (single_generate, loop_generate, single_train, loop_train):
            call.assert_not_called()


def test_resume_rejects_swapped_pools_before_reusing_results(config: dict[str, Any]) -> None:
    config["eval"].update(seed=200, n_episodes=2)
    previous = Path("results/run/config.yaml")
    previous.parent.mkdir(parents=True)
    original = yaml.safe_dump(config)
    previous.write_text(original, encoding="utf-8")
    config["text2reward"]["val_seed"] = 200
    config["eval"]["seed"] = 100
    Path("run.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    with (
        patch("sys.argv", ["script", "--config", "run.yaml", "--resume"]),
        patch.object(loop, "generate_reward") as generate,
        pytest.raises(ValueError, match="different seed pools"),
    ):
        loop.main()
    generate.assert_not_called()
    assert previous.read_text(encoding="utf-8") == original
    assert not Path("models").exists()


def test_reward_checks_use_training_seed_for_state_and_action() -> None:
    with gym.make("LunarLander-v3") as env:
        first_obs, _ = env.reset(seed=42)
        env.action_space.seed(42)
        first_action = env.action_space.sample()
    calls = []

    def reward(prev_obs: Any, action: Any, *args: Any) -> dict[str, float]:
        calls.append((prev_obs, action))
        return {"constant": 1.0}

    valid, error = validate_reward_fn(reward, "LunarLander-v3", {}, seed=42)
    assert valid, error
    assert calls[0][0].tolist() == first_obs.tolist()
    assert calls[0][1] == first_action


def test_loop_records_validation_episodes(config: dict[str, Any]) -> None:
    config["eval"]["seed"] = 102
    Path("run.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")

    def fake_reward(artifact_dir: Path, **kwargs: Any) -> Path:
        artifact_dir.mkdir(parents=True)
        path = artifact_dir / "active_reward.py"
        path.write_text("# fake", encoding="utf-8")
        return path

    with (
        patch("sys.argv", ["script", "--config", "run.yaml"]),
        patch.object(loop, "generate_reward", side_effect=fake_reward) as generate,
        patch.object(loop, "train_ppo_agent", return_value=(Path("model"), Path("norm"))) as fit,
        patch.object(loop, "evaluate_saved_model") as score,
        patch.object(loop, "format_validation_report"),
    ):
        score.return_value = {
            "success_rate": 50.0, "mean_reward": 1.0, "crash_rate": 0.0,
            "timeout_rate": 50.0, "mean_length": 600.0,
            "episodes": [{"seed": 100}, {"seed": 101}],
        }
        loop.main()
        assert generate.call_args.kwargs["training_seed"] == 42
        assert fit.call_args.kwargs["seed"] == 42
        assert score.call_args.kwargs["seed"] == 100
        assert score.call_args.kwargs["n_episodes"] == 2
        assert score.call_args.kwargs["include_episodes"]
        path = Path("results/run/round_0/candidate_0/val_metrics.json")
        assert json.loads(path.read_text(encoding="utf-8")) == score.return_value
