import json
from collections.abc import Iterator
from hashlib import sha256
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from llm_reward import llm


ENV_ID = "LunarLander-v3"
ENV_KWARGS = {"enable_wind": True}
REWARD = (
    "def compute_reward(prev_obs, action, obs, terminated, truncated):\n"
    "    return {'distance': -abs(float(obs[0]))}\n"
)


@pytest.fixture
def offline() -> Iterator[None]:
    with (
        patch.object(llm, "LLMSettings") as settings,
        patch.object(llm, "OpenAI") as client,
        patch.object(llm, "_call_chat_with_backoff") as chat,
    ):
        yield
        settings.assert_not_called()
        client.assert_not_called()
        chat.assert_not_called()


@pytest.fixture
def chat() -> Iterator[Mock]:
    with (
        patch.object(llm, "LLMSettings") as settings,
        patch.object(llm, "OpenAI"),
        patch.object(llm, "_call_chat_with_backoff") as request,
    ):
        settings.return_value.configure_mock(
            model="test-model", temperature=0.3, max_tokens=1024, reasoning_effort="low", is_openai=False,
        )
        yield request


def test_validation_loads_the_exact_reviewed_bytes(tmp_path: Path) -> None:
    path = tmp_path / "reward.py"
    path.write_text("raise RuntimeError('changed after approval')")
    reward = llm.load_reward_fn(path, reviewed_source=REWARD.encode())
    assert reward(None, 0, [0.25], False, False) == {"distance": -0.25}


@pytest.mark.usefixtures("offline")
@pytest.mark.parametrize("method, raw", [
    ("text2reward", REWARD),
    ("eureka", f"Candidate\r\n```python\n{REWARD}```"),
])
def test_file_replay_archives_exact_prompt_response_and_extracted_code(
    tmp_path: Path, method: str, raw: str,
) -> None:
    folder = tmp_path / method
    response = tmp_path / f"{method}.txt"
    response.write_bytes(raw.encode())
    prompt = folder / "round" / "prompt.txt"
    system, user = llm.build_reward_prompt(method, ENV_ID)
    llm.write_reward_prompt(prompt, system, user)
    path = llm.generate_reward(
        ENV_ID, ENV_KWARGS, folder, method=method, training_seed=42,
        response_file=response, prompt_path=prompt,
    )
    expected = f"=== SYSTEM ===\n{system}\n\n=== USER ===\n{user}\n".encode()
    assert prompt.read_bytes() == expected
    assert path.read_bytes() == REWARD.encode()
    log = json.loads((folder / "generation_log.json").read_bytes())
    assert log["method"] == method
    assert log["source"] == "file"
    assert log["response_file"] == str(response)
    assert log["response_sha256"] == sha256(response.read_bytes()).hexdigest()
    assert log["prompt_sha256"] == sha256(prompt.read_bytes()).hexdigest()
    assert log["code_sha256"] == sha256(path.read_bytes()).hexdigest()
    assert "model" not in log
    assert log["total_attempts"] == 1
    assert log["first_try_success"]
    assert (folder / log["history"][0]["response_file"]).read_bytes() == raw.encode()


@pytest.mark.usefixtures("offline")
def test_file_failure_is_logged_once_without_api_repair(tmp_path: Path) -> None:
    response = tmp_path / "invalid.py"
    response.write_text(REWARD.replace("-abs(float(obs[0]))", "float('nan') if truncated else 0.0"))
    with pytest.raises(RuntimeError):
        llm.generate_reward(
            ENV_ID, ENV_KWARGS, tmp_path, method="eureka", training_seed=17,
            response_file=response, max_fix_attempts=3,
        )
    log = json.loads((tmp_path / "generation_log.json").read_bytes())
    assert log["total_attempts"] == 1
    assert not log["first_try_success"]
    assert "truncated=True" in log["history"][0]["error"]
    assert not (tmp_path / "active_reward.py").exists()


def approve(tmp_path: Path, attempt: int) -> None:
    candidate = tmp_path / f"attempt_{attempt}_reward.py"
    candidate.with_suffix(".sha256").write_text(sha256(candidate.read_bytes()).hexdigest())


def test_pending_candidate_never_executes_or_pays_again_without_matching_approval(tmp_path: Path, chat: Mock) -> None:
    chat.return_value = REWARD
    with patch.object(llm, "load_reward_fn") as load:
        for _ in range(2):
            with pytest.raises(llm.ReviewRequired):
                llm.generate_reward(ENV_ID, ENV_KWARGS, tmp_path, method="eureka", training_seed=42)
        assert not (tmp_path / "active_reward.py").exists()
        (tmp_path / "attempt_1_reward.sha256").write_text("wrong")
        with pytest.raises(ValueError, match="Approval"):
            llm.generate_reward(ENV_ID, ENV_KWARGS, tmp_path, method="eureka", training_seed=42)
        approve(tmp_path, 1)
        (tmp_path / "attempt_1_reward.py").write_text(REWARD + "# changed")
        with pytest.raises(ValueError, match="changed"):
            llm.generate_reward(ENV_ID, ENV_KWARGS, tmp_path, method="eureka", training_seed=42)
        load.assert_not_called()
    chat.assert_called_once()


def test_api_repairs_eureka_function_using_refinement_context(tmp_path: Path, chat: Mock) -> None:
    chat.side_effect = ["def invalid(", REWARD]

    def generate() -> Path:
        return llm.generate_reward(
            ENV_ID, ENV_KWARGS, tmp_path, method="eureka", training_seed=42,
            prev_best_code=REWARD, validation_report="Score: 4/20", human_feedback="drifts left",
        )

    with pytest.raises(llm.ReviewRequired):
        generate()
    approve(tmp_path, 1)
    with patch.object(llm, "load_reward_fn", side_effect=ValueError("private-local-error")):
        with pytest.raises(llm.ReviewRequired):
            generate()
    approve(tmp_path, 2)
    path = generate()
    assert path.read_text() == REWARD
    assert chat.call_count == 2
    messages = chat.call_args.args[2]
    assert [msg["role"] for msg in messages] == ["system", "user", "assistant", "user"]
    for text in ("self.world.Step", REWARD.strip(), "Score: 4/20", "drifts left"):
        assert text in messages[1]["content"]
    assert messages[2]["content"] == "def invalid("
    assert "failed local validation" in messages[3]["content"]
    assert "private-local-error" not in str(messages)
    log = json.loads((tmp_path / "generation_log.json").read_bytes())
    assert log["mode"] == "refinement"
    assert log["model"] == "test-model"
    assert log["source"] == "api"
    assert "api_key" not in log
    assert not log["first_try_success"]
    assert [entry["is_valid"] for entry in log["history"]] == [False, True]


def test_all_invalid_api_attempts_still_have_history(tmp_path: Path, chat: Mock) -> None:
    chat.side_effect = ["def invalid(", "missing_function = True"]

    def generate() -> Path:
        return llm.generate_reward(
            ENV_ID, ENV_KWARGS, tmp_path, method="text2reward", training_seed=42,
            max_fix_attempts=2, few_shot=True,
        )

    for attempt in (1, 2):
        with pytest.raises(llm.ReviewRequired):
            generate()
        approve(tmp_path, attempt)
    for _ in range(2):
        with pytest.raises(llm.InvalidReward):
            generate()
    assert chat.call_count == 2
    log = json.loads((tmp_path / "generation_log.json").read_bytes())
    assert "inverted pendulum" in (tmp_path / "prompt.txt").read_text()
    assert log["total_attempts"] == 2
    assert not log["is_valid"]
    for entry in log["history"]:
        assert entry["error"]
        code = (tmp_path / entry["code_file"]).read_bytes()
        assert entry["code_sha256"] == sha256(code).hexdigest()
    assert not (tmp_path / "active_reward.py").exists()


@pytest.mark.usefixtures("offline")
@pytest.mark.parametrize("args", [
    {"method": "unknown"}, {"env_id": "Ant-v5"}, {"few_shot": True},
    {"prev_best_code": REWARD}, {"validation_report": "4/20"},
    {"human_feedback": "drifting"}, {"env_kwargs": {"continuous": True}},
    {"env_kwargs": {}}, {"env_kwargs": {"enable_wind": False}},
    {"max_fix_attempts": 0},
])
def test_invalid_inputs_fail_before_credentials(tmp_path: Path, args: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        llm.generate_reward(
            artifact_dir=tmp_path, training_seed=42,
            **{"method": "eureka", "env_id": ENV_ID, "env_kwargs": ENV_KWARGS, **args},
        )


@pytest.mark.usefixtures("offline")
def test_invalid_files_fail_before_credentials(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="missing.py"):
        llm.generate_reward(
            ENV_ID, ENV_KWARGS, tmp_path, method="eureka", training_seed=42,
            response_file=tmp_path / "missing.py",
        )
    prompt = tmp_path / "existing.txt"
    prompt.write_text("original")
    with pytest.raises(ValueError, match="prompt differs"):
        llm.generate_reward(
            ENV_ID, ENV_KWARGS, tmp_path, method="eureka", training_seed=42,
            prompt_path=prompt,
        )
    assert prompt.read_text() == "original"
