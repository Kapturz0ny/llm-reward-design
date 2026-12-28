import json
from hashlib import sha256
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import yaml

from scripts import evaluate


@pytest.fixture(autouse=True)
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def config() -> dict[str, Any]:
    return {
        "experiment_name": "agent", "seed": 42,
        "env": {"id": "LunarLander-v3", "reward_type": "text2reward"},
        "text2reward": {"val_seed": 600, "val_episodes": 2},
        "eval": {"seed": 602, "n_episodes": 1, "checkpoint": "final", "video_episodes": 3},
    }


def run_evaluation(config: dict[str, Any], *flags: str) -> None:
    Path("demo.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    with patch("sys.argv", ["evaluate.py", "--config", "demo.yaml", *flags]):
        evaluate.main()


def test_validation_does_not_replace_test_results_or_record_test_seeds(config: dict[str, Any]) -> None:
    root = Path("results/demo_random")
    with patch.object(evaluate, "record_agent_video") as record:
        run_evaluation(config, "--random")
        original = (root / "evaluation.json").read_bytes()
        test = json.loads(original)
        assert test["split"] == "test"
        assert [ep["seed"] for ep in test["episodes"]] == [602]
        run_evaluation(config, "--random", "--validation")
        validation = json.loads((root / "validation/evaluation.json").read_bytes())
        assert validation["split"] == "validation"
        assert [ep["seed"] for ep in validation["episodes"]] == [600, 601]
        assert (root / "evaluation.json").read_bytes() == original
        assert record.call_args.kwargs["video_dir"] == root / "validation/videos"
        assert record.call_args.kwargs["seed"] == 600
        assert record.call_args.kwargs["n_episodes"] == 2


def test_validation_reads_training_artifacts_from_experiment_root(config: dict[str, Any]) -> None:
    config["eval"]["record_video"] = False
    checkpoint = Path("models/agent/final")
    checkpoint.mkdir(parents=True)
    folder = Path("results/agent/text2reward")
    folder.mkdir(parents=True)
    (folder / "active_reward.py").write_bytes(b"reward")
    (folder / "generation_log.json").write_text(json.dumps({
        "method": "text2reward", "code_sha256": sha256(b"reward").hexdigest(), "is_valid": True,
    }))
    (checkpoint / "model.zip").touch()
    (checkpoint / "vec_normalize.pkl").touch()
    with (
        patch.object(evaluate, "evaluate_saved_model", return_value={}) as score,
        patch.object(evaluate, "print_metrics_table"),
    ):
        run_evaluation(config, "--validation")
    score.assert_called_once_with(
        {**config["env"], "reward_file": "results/agent/text2reward/active_reward.py"},
        checkpoint / "model.zip", checkpoint / "vec_normalize.pkl",
        2, seed=600, include_episodes=True,
    )
    report = json.loads(Path("results/agent/validation/evaluation.json").read_bytes())
    assert report["policy"] == {
        "experiment_name": "agent",
        "config_sha256": sha256(Path("demo.yaml").read_bytes()).hexdigest(),
        "model_sha256": sha256((checkpoint / "model.zip").read_bytes()).hexdigest(),
        "vec_normalize_sha256": sha256((checkpoint / "vec_normalize.pkl").read_bytes()).hexdigest(),
    }
    assert not Path("results/agent/evaluation.json").exists()


def test_rejects_overlapping_pools_before_evaluation(config: dict[str, Any]) -> None:
    config["eval"]["seed"] = 601
    with pytest.raises(ValueError, match="Overlapping seed pools"):
        run_evaluation(config, "--validation", "--random")
    assert not Path("results").exists()


def test_random_evaluation_needs_no_training_config() -> None:
    minimal_config = {
        "env": {"id": "LunarLander-v3"},
        "eval": {"seed": 704, "n_episodes": 1, "record_video": False},
    }
    run_evaluation(minimal_config, "--random")
    report = json.loads(Path("results/demo_random/evaluation.json").read_bytes())
    assert report["episodes"][0]["seed"] == 704


def test_non_finite_scores_preserve_previous_report(config: dict[str, Any]) -> None:
    report = Path("results/demo_random/validation/evaluation.json")
    report.parent.mkdir(parents=True)
    report.write_text("original", encoding="utf-8")
    with (
        patch.object(evaluate, "evaluate_policy_episodes", return_value={"mean_reward": float("nan")}),
        pytest.raises(ValueError),
    ):
        run_evaluation(config, "--random", "--validation")
    assert report.read_text(encoding="utf-8") == "original"
