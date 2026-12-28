import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from llm_reward.seeds import experiment_seed_pools
from scripts import run_lunar_pilot as pilot


@pytest.fixture
def config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    monkeypatch.chdir(tmp_path)
    return {
        "experiment_name": "pilot",
        "seed": 42,
        "total_timesteps": 256,
        "eval_freq": 128,
        "n_eval_episodes": 2,
        "env": {"id": "LunarLander-v3", "n_envs": 2, "reward_type": "expert"},
        "ppo": {"policy": "MlpPolicy", "n_steps": 48},
        "pilot": {"seed": 30000, "n_episodes": 4, "wind_powers": [5, 15]},
        "text2reward": {"val_seed": 50000, "val_episodes": 3},
        "eval": {"seed": 99999, "n_episodes": 3},
    }


@pytest.mark.parametrize("seed", [40, 43, 10041, 50002, 99997])
def test_refuses_overlapping_seed_pools(config: dict[str, Any], seed: int) -> None:
    config["pilot"]["seed"] = seed
    with pytest.raises(ValueError, match="Overlapping seed pools"):
        experiment_seed_pools(config)


@pytest.mark.parametrize("winds", [[15, 15.0], [], [-1], [float("nan")], ["15"]])
def test_rejects_duplicate_or_invalid_winds_before_training(
    config: dict[str, Any], winds: list[float | str],
) -> None:
    config["pilot"]["wind_powers"] = winds
    with patch.object(pilot, "train_ppo_agent") as train, pytest.raises(ValueError, match="wind_powers"):
        pilot.run_pilot(config)
    train.assert_not_called()


def test_expert_and_random_share_pilot_pool_in_each_condition(config: dict[str, Any]) -> None:
    with (
        patch.object(pilot, "train_ppo_agent") as train,
        patch.object(pilot, "evaluate_saved_model") as score_ppo,
        patch.object(pilot, "build_vec_env") as random_env,
        patch.object(pilot, "evaluate_policy_episodes") as score_random,
    ):
        train.side_effect = [
            (Path("wind5/model.zip"), Path("wind5/vec_normalize.pkl")),
            (Path("wind15/model.zip"), Path("wind15/vec_normalize.pkl")),
        ]
        score_ppo.return_value = {"success_rate": 50.0}
        score_random.return_value = {"success_rate": 0.0}
        path = pilot.run_pilot(config)
        assert path == Path("results/pilot/pilot.json")
        report = json.loads(path.read_text(encoding="utf-8"))
        assert report["seed_pools"]["pilot"] == {"first": 30000, "last": 30003}
        assert report["config"] == config
        assert report["checkpoint"] == "final"
        assert report["rollout_timesteps"] == 96
        assert report["trained_timesteps_per_condition"] == 288
        assert set(report["versions"]) == {
            "python", "gymnasium", "torch", "stable-baselines3", "box2d"
        }
        assert [c["wind_power"] for c in report["conditions"]] == [5, 15]
        assert train.call_count == 2
        for i, wind in enumerate([5, 15]):
            args = train.call_args_list[i].kwargs
            assert args["checkpoint"] == "final"
            assert args["seed"] == 42
            assert args["env_config"]["kwargs"]["wind_power"] == wind
            assert args["env_config"]["reward_type"] == "expert"
            assert args["ppo_config"] == config["ppo"]
            assert args["total_timesteps"] == config["total_timesteps"]
            assert score_ppo.call_args_list[i].args[0] == args["env_config"]
            assert random_env.call_args_list[i].args[0] == args["env_config"]
            for scorer in (score_ppo, score_random):
                assert scorer.call_args_list[i].kwargs == {
                    "n_episodes": 4, "seed": 30000, "include_episodes": True
                }
            assert report["conditions"][i]["ppo"] == score_ppo.return_value
            assert report["conditions"][i]["random"] == score_random.return_value
        assert train.call_args_list[0].kwargs["models_dir"] != train.call_args_list[1].kwargs["models_dir"]
        assert random_env.return_value.close.call_count == 2
        with pytest.raises(FileExistsError):
            pilot.run_pilot(config)
        assert train.call_count == 2
