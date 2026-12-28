import json
from contextlib import closing
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

import pytest
import yaml

from llm_reward.envs import build_vec_env
from llm_reward.runner import evaluate_policy_episodes
from llm_reward.seeds import experiment_seed_pools
from scripts import evaluate, run_t2r_loop as loop, train


ROOT = Path("results/run")


@pytest.fixture(autouse=True)
def settings(monkeypatch: pytest.MonkeyPatch) -> Mock:
    mock = Mock(side_effect=AssertionError)
    monkeypatch.setattr("llm_reward.llm.LLMSettings", mock)
    return mock


@pytest.fixture
def config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    config = yaml.safe_load(Path("configs/lunar_eureka.yaml").read_text())
    config["experiment_name"] = "run"
    config["eureka"].update(val_seed=555, val_episodes=2)
    monkeypatch.chdir(tmp_path)
    return config


def run_loop(config: dict[str, Any], *args: str) -> None:
    Path("run.yaml").write_text(yaml.safe_dump(config))
    with patch("sys.argv", ["run_t2r_loop.py", "--config", "run.yaml", *args]):
        loop.main()


def test_offline_rounds_select_by_task_then_original_return(config: dict[str, Any], settings: Mock) -> None:
    offline = ["--responses-dir", "reviewed"]
    with patch.object(loop, "train_ppo_agent") as fit:
        run_loop(config, *offline)
        fit.assert_not_called()
    assert "self.world.Step" in (ROOT / "round_0/prompt.txt").read_text()
    with pytest.raises(ValueError, match="response source"):
        run_loop(config, "--resume")
    for r in range(2):
        folder = Path(f"reviewed/round_{r}")
        folder.mkdir(parents=True)
        for k in range(2):
            (folder / f"candidate_{k}.py").write_text(
                "def compute_reward(prev_obs, action, obs, terminated, truncated):\n"
                f"    return {{'r{r}k{k}': {4 - 2*r - k}.0}}\n"
            )
    scores = [
        dict(success_rate=success, mean_reward=score, std_reward=1.0, mean_length=10,
             landed_outside_rate=0, crash_rate=0, timeout_rate=0, mean_final_distance=0,
             mean_active_reward=1000 - i, std_active_reward=1)
        for i, (success, score) in enumerate([(0, 100), (50, 20), (50, 30), (50, 40)])
    ]
    with (
        patch.object(loop, "train_ppo_agent", return_value=(Path("model"), Path("norm"))) as fit,
        patch.object(loop, "evaluate_saved_model", side_effect=scores) as score,
    ):
        run_loop(config, *offline, "--resume")
        run_loop(config, *offline, "--resume")
    settings.assert_not_called()
    assert fit.call_count == 4
    assert score.call_count == 4
    for call in score.call_args_list:
        assert call.kwargs["env_config"]["reward_type"] == "eureka"
        assert (call.kwargs["seed"], call.kwargs["n_episodes"]) == (555, 2)
    prompt = (ROOT / "round_1/prompt.txt").read_text()
    assert "r0k1" in prompt
    assert "r0k0" not in prompt
    assert "50.0%" in prompt
    assert "self.world.Step" in prompt
    assert "r1k1" in (ROOT / "best_overall_reward.py").read_text()
    summary = json.loads((ROOT / "evolution_summary.json").read_text())
    assert summary["method"] == "eureka"
    assert summary["overall_best"]["mean_reward"] == 40
    config["env"]["reward_type"] = "text2reward"
    with pytest.raises(ValueError, match="different reward method"):
        run_loop(config, *offline, "--resume")
    config["env"]["reward_type"] = "eureka"
    winner = ROOT / "round_0/candidate_1/eureka/active_reward.py"
    winner.write_text("# replaced after scoring")
    with pytest.raises(ValueError, match="generation log"):
        run_loop(config, *offline, "--resume")


def test_resume_legacy_text2reward_attempt_without_hashes(config: dict[str, Any]) -> None:
    config["env"]["reward_type"] = "text2reward"
    config["text2reward"] = config.pop("eureka")
    folder = ROOT / "round_0/candidate_0/text2reward"
    folder.mkdir(parents=True)
    (ROOT / "config.yaml").write_text(yaml.safe_dump(config))
    attempt = folder / "attempt_1_reward.py"
    active = folder / "active_reward.py"
    attempt.write_text("# accepted")
    active.write_bytes(attempt.read_bytes())
    log = dict(method="text2reward", model="gemini", mode="initial",
               env_id="LunarLander-v3", few_shot=False, human_feedback=None,
               total_attempts=1, history=[dict(is_valid=True, code_file=attempt.name)])
    record = folder / "generation_log.json"
    record.write_text(json.dumps(log))
    with (
        patch.object(loop, "LLMSettings", return_value=Mock(model="gemini")),
        patch.object(loop, "train_ppo_agent", side_effect=RuntimeError("training started")) as fit,
    ):
        with pytest.raises(RuntimeError, match="training started"):
            run_loop(config, "--resume")
        active.write_text("# changed")
        with pytest.raises(ValueError, match="generation log"):
            run_loop(config, "--resume")
        active.write_bytes(attempt.read_bytes())
        record.write_text(json.dumps(dict(log, few_shot=True)))
        with pytest.raises(ValueError, match="generation log"):
            run_loop(config, "--resume")
        fit.assert_called_once()


def test_partial_round_protects_cached_scores_and_budget(config: dict[str, Any]) -> None:
    offline = ["--responses-dir", "reviewed"]
    response = Path("reviewed/round_0/candidate_0.py")
    response.parent.mkdir(parents=True)
    response.write_text(
        "def compute_reward(prev_obs, action, obs, terminated, truncated):\n"
        "    return {'step': 1.0}\n"
    )
    with (
        patch.object(loop, "train_ppo_agent", return_value=(Path("model"), Path("norm"))) as fit,
        patch.object(loop, "evaluate_saved_model", return_value=dict(
            success_rate=0, mean_reward=0, mean_length=10, timeout_rate=0, crash_rate=100,
        )),
    ):
        run_loop(config, *offline)
        for setting in ("n_rounds", "n_candidates"):
            config["eureka"][setting] = 1
            with pytest.raises(ValueError, match="candidate count"):
                run_loop(config, *offline, "--resume")
            config["eureka"][setting] = 2
        reward = ROOT / "round_0/candidate_0/eureka/active_reward.py"
        reward.write_text("# unrelated code")
        with pytest.raises(ValueError, match="generation log"):
            run_loop(config, *offline, "--resume")
        fit.assert_called_once()


def test_mismatched_archived_feedback_stops_before_training(config: dict[str, Any]) -> None:
    folder = Path("reviewed/round_0")
    folder.mkdir(parents=True)
    (folder / "prompt.txt").write_text("Different previous winner")
    with patch.object(loop, "generate_reward") as generate:
        with pytest.raises(ValueError, match="archived prompt"):
            run_loop(config, "--responses-dir", "reviewed")
        generate.assert_not_called()


def test_overwrite_protects_offline_responses(config: dict[str, Any]) -> None:
    with patch.object(loop, "prepare_experiment_dirs") as prepare:
        with pytest.raises(ValueError, match="remove the offline"):
            run_loop(config, "--responses-dir", "results/run/answers", "--overwrite")
        prepare.assert_not_called()


@pytest.mark.parametrize("configured", ("frozen.py", None))
def test_train_rejects_overwrite_before_generation_or_writes(
    config: dict[str, Any], configured: str | None,
) -> None:
    config["eureka"]["overwrite"] = True
    config["env"]["reward_file"] = configured
    reward = Path(configured) if configured else ROOT / "eureka/active_reward.py"
    reward.parent.mkdir(parents=True, exist_ok=True)
    reward.write_text("# existing reward")
    Path("run.yaml").write_text(yaml.safe_dump(config))
    with (
        patch("sys.argv", ["train.py", "--config", "run.yaml"]),
        patch("llm_reward.llm.generate_reward") as generate,
        patch.object(train, "train_ppo_agent") as fit,
    ):
        with pytest.raises(ValueError, match="overwrite conflicts"):
            train.main()
        generate.assert_not_called()
        fit.assert_not_called()
        assert reward.read_text() == "# existing reward"
        assert not Path("models").exists()
        assert not (ROOT / "config.yaml").exists()


def test_train_rejects_modified_automatic_reward(config: dict[str, Any]) -> None:
    folder = ROOT / "eureka"
    folder.mkdir(parents=True)
    (folder / "generation_log.json").write_text(json.dumps({
        "method": "eureka", "code_sha256": "0" * 64, "is_valid": True,
    }))
    (folder / "active_reward.py").write_text("# changed")
    Path("run.yaml").write_text(yaml.safe_dump(config))
    with patch("sys.argv", ["train.py", "--config", "run.yaml"]), patch.object(train, "train_ppo_agent") as fit:
        with pytest.raises(ValueError, match="generation log"):
            train.main()
        fit.assert_not_called()


def test_training_pauses_while_reward_awaits_review(config: dict[str, Any]) -> None:
    Path("run.yaml").write_text(yaml.safe_dump(config))
    with (
        patch("sys.argv", ["train.py", "--config", "run.yaml"]),
        patch("llm_reward.llm.generate_reward", side_effect=loop.ReviewRequired("Review pending")),
        patch.object(train, "train_ppo_agent") as fit,
    ):
        with pytest.raises(SystemExit) as pause:
            train.main()
        assert pause.value.code == 2
        fit.assert_not_called()
    assert not Path("models").exists()


@pytest.mark.parametrize("setting", ("eval_freq", "n_eval_episodes"))
def test_resume_best_keeps_checkpoint_selection_settings(
    config: dict[str, Any], setting: str,
) -> None:
    config["eval"]["checkpoint"] = "best"
    run_loop(config, "--responses-dir", "reviewed")
    previous = ROOT / "config.yaml"
    original = previous.read_bytes()
    config[setting] += 1
    with pytest.raises(ValueError, match=setting):
        run_loop(config, "--responses-dir", "reviewed", "--resume")
    assert previous.read_bytes() == original


def test_api_resume_preserves_exhausted_attempts_and_pauses_at_next_candidate(config: dict[str, Any]) -> None:
    config["eureka"]["max_fix_attempts"] = 1
    log = ROOT / "round_0/candidate_0/eureka/generation_log.json"
    log.parent.mkdir(parents=True)
    original = json.dumps(dict(model="mock", is_valid=False, total_attempts=1, max_attempts=1))
    log.write_text(original)
    (ROOT / "config.yaml").write_text(yaml.safe_dump(dict(config, response_source="api")))
    with (
        patch.object(loop, "LLMSettings", return_value=Mock(model="mock")),
        patch.object(loop, "generate_reward", side_effect=loop.ReviewRequired("Review pending")) as generate,
        patch.object(loop, "train_ppo_agent") as fit,
    ):
        config["eureka"]["max_fix_attempts"] = 2
        with pytest.raises(ValueError, match="max_fix_attempts"):
            run_loop(config, "--resume")
        config["eureka"]["max_fix_attempts"] = 1
        with pytest.raises(SystemExit) as pause:
            run_loop(config, "--resume")
        assert pause.value.code == 2
        generate.assert_called_once()
        assert generate.call_args.kwargs["artifact_dir"] == ROOT / "round_0/candidate_1/eureka"
        assert log.read_text() == original
        fit.assert_not_called()


def test_single_file_changes_active_reward_only(config: dict[str, Any], settings: Mock) -> None:
    reward = Path("frozen.py")
    reward.write_text(
        "def compute_reward(prev_obs, action, obs, terminated, truncated):\n"
        "    return {'step': 1.0, 'action': float(action)}\n"
    )
    config["env"]["reward_file"] = str(reward)
    Path("run.yaml").write_text(yaml.safe_dump(config))
    with patch("sys.argv", ["train.py", "--config", "run.yaml"]), patch.object(train, "train_ppo_agent") as fit:
        train.main()
    settings.assert_not_called()
    env_config = fit.call_args.kwargs["env_config"]
    env_config["n_envs"] = 1
    scores = []
    for method in ("expert", "eureka"):
        with closing(build_vec_env({**env_config, "reward_type": method}, seed=42)) as env:
            scores.append(evaluate_policy_episodes(env, 2, 555, include_episodes=True))
    assert scores[0]["episodes"] == scores[1]["episodes"]
    assert scores[0]["mean_active_reward"] != scores[1]["mean_active_reward"]
    assert scores[1]["reward_components_stats"]["step"]["mean"] == scores[1]["mean_length"]


def test_eureka_validation_pool_guarded_and_selected_by_evaluate(config: dict[str, Any]) -> None:
    config["eval"]["seed"] = 556
    with pytest.raises(ValueError, match="Overlapping seed pools"):
        run_loop(config)
    assert not ROOT.exists()
    config["eval"]["seed"] = 557
    Path("run.yaml").write_text(yaml.safe_dump(config))
    with patch("sys.argv", ["evaluate.py", "--config", "run.yaml", "--validation", "--random"]):
        evaluate.main()
    report = json.loads(Path("results/run_random/validation/evaluation.json").read_text())
    assert [ep["seed"] for ep in report["episodes"]] == [555, 556]
    saved = yaml.safe_load(Path("results/run_random/validation/config.yaml").read_text())
    assert experiment_seed_pools(saved)["reserved_validation"] == range(555, 557)
