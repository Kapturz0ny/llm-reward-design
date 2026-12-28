from typing import Any

import pytest

from llm_reward.seeds import experiment_seed_pools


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
