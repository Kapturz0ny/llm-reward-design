import json
import os
from collections.abc import Iterator
from hashlib import sha256
from pathlib import Path
from unittest.mock import Mock, patch

import httpx2 as httpx
import pytest
import yaml

from llm_reward.api_budget import ApiBudget, BudgetExceeded
from llm_reward.llm import LLMSettings, ReviewRequired, generate_reward
from scripts import check_openai, run_t2r_loop


ROOT = Path(__file__).resolve().parents[1]


def approve(candidate: Path) -> None:
    candidate.with_suffix(".sha256").write_text(sha256(candidate.read_bytes()).hexdigest())


def reply(text: str) -> httpx.Response:
    return httpx.Response(200, json={
        "model": "gpt-6-luna",
        "choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120,
                  "prompt_tokens_details": {"cached_tokens": 40, "cache_write_tokens": 20}},
    })


@pytest.fixture(autouse=True)
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.chdir(tmp_path)
    with patch.dict(os.environ, {}, clear=True):
        Path(".env").write_text("OPENAI_API_KEY=mock-secret\n")
        yield


@pytest.fixture(autouse=True)
def http() -> Iterator[Mock]:
    with patch.object(httpx.HTTPTransport, "handle_request") as request:
        yield request


@pytest.fixture(autouse=True)
def sleep() -> Iterator[Mock]:
    with patch("llm_reward.llm.time.sleep") as wait:
        yield wait


def test_original_gemini_template_keeps_google_request_and_key(http: Mock) -> None:
    Path(".env").write_text((ROOT / ".env.example").read_text().replace("your_api_key_here", "google-test"))
    os.environ["OPENAI_API_KEY"] = "openai-test"
    http.return_value = reply("def compute_reward(*args): return {'score': 1.0}")
    with pytest.raises(ReviewRequired):
        generate_reward("LunarLander-v3", {"enable_wind": True}, Path("candidate"),
                        training_seed=42, method="text2reward")
    http.assert_called_once()
    request = http.call_args.args[0]
    assert str(request.url) == "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
    assert request.headers["authorization"] == "Bearer google-test"
    payload = json.loads(request.content)
    assert payload["model"] == "gemini-4-hydrogen"
    assert payload["temperature"] == 0.7
    assert payload["max_tokens"] == 8192
    assert payload["reasoning_effort"] == "medium"
    assert "max_completion_tokens" not in payload
    assert not Path("candidate/api_usage.sqlite3").exists()


def test_gemini_default_and_explicit_model() -> None:
    Path(".env").write_text(
        "LLM_API_KEY=google-test\nLLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai\n"
    )
    assert LLMSettings().model == "gemini-4-hydrogen"
    os.environ["LLM_MODEL"] = "custom-model"
    assert LLMSettings().model == "custom-model"


def test_openai_template_uses_openai_key() -> None:
    Path(".env").write_text((ROOT / ".env.openai.example").read_text().replace("your_api_key_here", "openai-test"))
    os.environ["LLM_API_KEY"] = "google-test"
    settings = LLMSettings()
    assert settings.is_openai
    assert settings.model == "gpt-6-luna"
    assert settings.api_key.get_secret_value() == "openai-test"


def test_dotenv_provider_separation() -> None:
    settings = LLMSettings()
    assert settings.api_key.get_secret_value() == "mock-secret"
    assert "mock-secret" not in settings.model_dump_json()
    assert settings.budget_usd == 5
    os.environ["LLM_MODEL"] = "other"
    with pytest.raises(ValueError, match="budget rates"):
        LLMSettings()
    os.environ["LLM_BASE_URL"] = "https://example.org/v1"
    with pytest.raises(ValueError, match="LLM_API_KEY") as error:
        LLMSettings()
    assert "mock-secret" not in str(error.value)
    os.environ["LLM_API_KEY"] = "other-key"
    assert LLMSettings().api_key.get_secret_value() == "other-key"


def test_existing_llm_key_works_with_example_placeholder() -> None:
    Path(".env").write_text("OPENAI_API_KEY=your_api_key_here\nLLM_API_KEY=old-key\n")
    assert LLMSettings().api_key.get_secret_value() == "old-key"


def test_check_default_is_offline_and_live_is_one_minimal_request(
    http: Mock, capsys: pytest.CaptureFixture[str],
) -> None:
    with patch("sys.argv", ["check_openai.py"]):
        check_openai.main()
    http.assert_not_called()
    http.return_value = reply("OK")
    with patch("sys.argv", ["check_openai.py", "--live"]):
        check_openai.main()
    http.assert_called_once()
    request = http.call_args.args[0]
    assert str(request.url) == "https://api.openai.com/v1/chat/completions"
    assert request.headers["authorization"] == "Bearer mock-secret"
    payload = json.loads(request.content)
    assert payload["model"] == "gpt-6-luna"
    assert payload["messages"] == [{"role": "user", "content": "Reply only with OK."}]
    assert payload["max_completion_tokens"] == 32
    assert "max_tokens" not in payload
    assert "temperature" not in payload
    assert "mock-secret" not in capsys.readouterr().out
    assert ApiBudget(Path("results/openai_check"), 1).total_usd() == 0.0000169


def test_failed_check_never_retries_or_echoes_provider_error(
    http: Mock, sleep: Mock, capsys: pytest.CaptureFixture[str],
) -> None:
    http.side_effect = [httpx.Response(500, json={"error": {"message": "mock-secret"}})]
    with patch("sys.argv", ["check_openai.py", "--live"]), pytest.raises(RuntimeError) as error:
        check_openai.main()
    http.assert_called_once()
    sleep.assert_not_called()
    assert "mock-secret" not in str(error.value) + capsys.readouterr().out
    assert ApiBudget(Path("results/openai_check"), 1).total_usd() > 0


def test_empty_reply_and_repair_are_charged_to_one_ledger(http: Mock, sleep: Mock) -> None:
    good = "def compute_reward(*args):\n    return {'test': 1.0}"
    http.side_effect = [reply(""), reply("def bad("), reply(good)]
    root = Path("results/run")
    for attempt in (1, 2):
        with pytest.raises(ReviewRequired):
            generate_reward("LunarLander-v3", {"enable_wind": True}, root / "candidate",
                            training_seed=42, method="eureka", experiment_dir=root)
        approve(root / "candidate" / f"attempt_{attempt}_reward.py")
    path = generate_reward("LunarLander-v3", {"enable_wind": True}, root / "candidate",
                           training_seed=42, method="eureka", experiment_dir=root)
    assert path.read_text().strip() == good
    assert http.call_count == 3
    sleep.assert_called_once()
    assert ApiBudget(root, 1).total_usd() == pytest.approx(3 * 0.0000169)
    assert "mock-secret" not in (path.parent / "generation_log.json").read_text()


@pytest.fixture
def loop_args() -> list[str]:
    cfg = yaml.safe_load((ROOT / "configs/lunar_eureka.yaml").read_text())
    cfg["experiment_name"] = "run"
    Path("run.yaml").write_text(yaml.safe_dump(cfg))
    return ["run_t2r_loop.py", "--config", "run.yaml"]


def test_cli_stops_after_auth_failure(
    http: Mock, sleep: Mock, loop_args: list[str], capsys: pytest.CaptureFixture[str],
) -> None:
    http.return_value = httpx.Response(401, json={"error": {"message": "mock-secret"}})
    with patch("sys.argv", loop_args), pytest.raises(RuntimeError, match="401"):
        run_t2r_loop.main()
    http.assert_called_once()
    sleep.assert_not_called()
    assert "mock-secret" not in capsys.readouterr().out


def test_resume_reuses_paid_response_and_rejects_model_change(http: Mock, loop_args: list[str]) -> None:
    http.return_value = reply("def compute_reward(*args):\n    return {'test': 1.0}")
    with patch.object(run_t2r_loop, "train_ppo_agent", side_effect=RuntimeError("interrupted")) as fit:
        with patch("sys.argv", loop_args), pytest.raises(SystemExit) as pause:
            run_t2r_loop.main()
        assert pause.value.code == 2
        fit.assert_not_called()
        approve(Path("results/run/round_0/candidate_0/eureka/attempt_1_reward.py"))
        for _ in range(2):
            with patch("sys.argv", loop_args + ["--resume"]), pytest.raises(RuntimeError, match="interrupted"):
                run_t2r_loop.main()
        os.environ["LLM_MODEL"] = "gpt-5.4-mini"
        with patch("sys.argv", loop_args + ["--resume"]), pytest.raises(ValueError, match="different LLM"):
            run_t2r_loop.main()
    assert fit.call_count == 2
    http.assert_called_once()


def test_cli_stops_before_request_and_protects_ledger(http: Mock, loop_args: list[str]) -> None:
    os.environ["LLM_BUDGET_USD"] = "0.000001"
    for extra in [[], ["--resume"]]:
        with patch("sys.argv", loop_args + extra), pytest.raises(BudgetExceeded):
            run_t2r_loop.main()
    with patch("sys.argv", loop_args + ["--overwrite"]), pytest.raises(ValueError, match="ledger"):
        run_t2r_loop.main()
    http.assert_not_called()
