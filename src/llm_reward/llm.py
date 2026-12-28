import json
import re
import time
from hashlib import sha256
from pathlib import Path
from typing import Any, Dict, List, Optional

from openai import APIConnectionError, APIError, InternalServerError, OpenAI, RateLimitError
from openai.types.chat import ChatCompletionMessageParam
from openai.types.shared_params import ReasoningEffort
from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from llm_reward.api_budget import SUPPORTED_MODELS, ApiBudget
from llm_reward.prompts import get_reward_prompt_module
from llm_reward.rewards import load_reward_fn, validate_reward_fn


OPENAI_URL = "https://api.openai.com/v1"
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/openai"


class ReviewRequired(RuntimeError):
    """The API proposal was saved but has not been approved for execution."""


class InvalidReward(RuntimeError):
    """A candidate failed validation after all allowed repair attempts."""


class LLMSettings(BaseSettings):
    """Pydantic-validated LLM configuration loaded automatically from .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="LLM_",
        extra="ignore",
        hide_input_in_errors=True,
    )

    api_key: SecretStr = Field(default=SecretStr(""), exclude=True)
    openai_key: SecretStr = Field(default=SecretStr(""), validation_alias="OPENAI_API_KEY", exclude=True)
    base_url: str = OPENAI_URL
    model: str = "gpt-6-luna"
    budget_usd: float = Field(default=5.0, gt=0, allow_inf_nan=False)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(default=8192, gt=0)
    reasoning_effort: Optional[ReasoningEffort] = "medium"

    @property
    def is_openai(self) -> bool:
        return self.base_url.rstrip("/") == OPENAI_URL

    @model_validator(mode="after")
    def check_provider(self) -> "LLMSettings":
        missing = ("", "your_api_key_here")
        # Older Gemini configurations could rely on the model default.
        if self.base_url.rstrip("/") == GEMINI_URL and "model" not in self.model_fields_set:
            self.model = "gemini-4-hydrogen"
        if self.is_openai:
            if self.model not in SUPPORTED_MODELS:
                raise ValueError("No OpenAI budget rates for this LLM_MODEL.")
            if self.openai_key.get_secret_value().strip() not in missing:
                self.api_key = self.openai_key
        elif self.model in SUPPORTED_MODELS or "api.openai.com" in self.base_url.lower():
            raise ValueError("Use the standard OpenAI endpoint for budgeted models.")
        if self.api_key.get_secret_value().strip() in missing:
            raise ValueError("Set OPENAI_API_KEY for OpenAI or LLM_API_KEY for the selected provider.")
        return self

    def client(self) -> OpenAI:
        # Every retry must have a separate budget reservation.
        return OpenAI(api_key=self.api_key.get_secret_value(), base_url=self.base_url, max_retries=0)


def extract_python_code(response_text: str) -> str:
    """Extracts Python code from the last ```python ... ``` markdown block."""
    pattern = r"```(?:python)?\s*(.*?)```"
    matches = re.findall(pattern, response_text, re.DOTALL)
    if matches:
        return str(matches[-1]).strip()
    return response_text.strip()


def _call_chat_with_backoff(
    client: OpenAI,
    settings: LLMSettings,
    messages: List[ChatCompletionMessageParam],
    *,
    budget: ApiBudget | None,
    label: str,
    max_attempts: int = 5,
) -> str:
    """Reserve each paid request separately, including empty replies and retries."""
    if settings.is_openai and budget is None:
        raise ValueError("OpenAI calls require an experiment budget.")
    # Text-only prompts. Allow one token per UTF-8 byte plus framing overhead.
    input_bound = len(json.dumps(messages, ensure_ascii=False).encode()) + 256 + 32 * len(messages)
    delay = 3.0
    for attempt in range(1, max_attempts + 1):
        try:
            if budget is not None:
                request_id = budget.reserve(label, settings.model, input_bound, settings.max_tokens)
                response = client.chat.completions.create(
                    model=settings.model,
                    messages=messages,
                    max_completion_tokens=settings.max_tokens,
                    reasoning_effort=settings.reasoning_effort,
                    service_tier="default",
                    store=False,
                )
                usage = response.usage
                if usage is None:
                    raise RuntimeError("Missing API usage. Retaining full reservation.")
                details = usage.prompt_tokens_details
                cost = budget.settle(
                    request_id, usage.prompt_tokens, usage.completion_tokens,
                    (details.cached_tokens or 0) if details else 0,
                    (details.cache_write_tokens or 0) if details else 0,
                )
                print(f"[OpenAI] {response.model} | {usage.prompt_tokens} input, "
                      f"{usage.completion_tokens} output | ${cost:.9f} | "
                      f"experiment incl. reservations ${budget.total_usd():.9f}")
            else:
                response = client.chat.completions.create(
                    model=settings.model,
                    messages=messages,
                    temperature=settings.temperature,
                    max_tokens=settings.max_tokens,
                    **({"reasoning_effort": settings.reasoning_effort} if settings.reasoning_effort else {}),
                )

            choice = response.choices[0] if response.choices else None
            content = choice.message.content if choice and choice.message else None
            if content and content.strip():
                return content
            failure = "Empty response"
        except APIError as exc:
            # Provider error messages can include fragments of credentials.
            failure = f"{type(exc).__name__} (HTTP {getattr(exc, 'status_code', 'unavailable')})"
            if not isinstance(exc, (InternalServerError, RateLimitError, APIConnectionError)) or (
                exc.code in ("insufficient_quota", "credit_balance_exhausted")
            ):
                raise RuntimeError(failure) from None
        if attempt == max_attempts:
            raise RuntimeError(failure)
        print(f"[LLM API] {failure}. Retrying in {delay:.0f}s.")
        time.sleep(delay)
        delay *= 2

    raise RuntimeError("Unreachable API retry state.")


def build_reward_prompt(
    method: str,
    env_id: str,
    *,
    few_shot: bool = False,
    prev_best_code: str | None = None,
    validation_report: str | None = None,
    human_feedback: str | None = None,
) -> tuple[str, str]:
    """Build the same messages for prompt export, offline replay and API generation."""
    prompt_mod = get_reward_prompt_module(method, env_id)
    if method == "eureka" and few_shot:
        raise ValueError("few_shot is only supported for text2reward.")
    if prev_best_code is None and validation_report is None:
        if human_feedback:
            raise ValueError("human_feedback requires a previous reward and validation report.")
        return prompt_mod.SYSTEM_PROMPT, prompt_mod.build_prompt(few_shot=few_shot)
    if not (prev_best_code and prev_best_code.strip() and validation_report and validation_report.strip()):
        raise ValueError("Refinement requires both prev_best_code and validation_report.")
    user_prompt = prompt_mod.build_refinement_prompt(
        prev_code=prev_best_code,
        validation_report=validation_report,
        human_feedback=human_feedback,
    )
    return prompt_mod.SYSTEM_PROMPT, user_prompt


def write_reward_prompt(path: Path, system: str, user: str) -> str:
    """All candidates in a round share the same exact prompt."""
    payload = f"=== SYSTEM ===\n{system}\n\n=== USER ===\n{user}\n".encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("xb") as file:
            file.write(payload)
    except FileExistsError:
        if path.read_bytes() != payload:
            raise ValueError(f"Existing prompt differs from the requested prompt: {path}") from None
    return sha256(payload).hexdigest()


def generate_reward(
    env_id: str,
    env_kwargs: Dict[str, Any],
    artifact_dir: Path,
    *,
    training_seed: int,
    method: str,
    response_file: Path | None = None,
    few_shot: bool = False,
    max_fix_attempts: int = 3,
    prev_best_code: Optional[str] = None,
    validation_report: Optional[str] = None,
    human_feedback: Optional[str] = None,
    prompt_path: Optional[Path] = None,
    experiment_dir: Path | None = None,
) -> Path:
    """Pause API proposals for review before validation. Offline responses are already reviewed."""
    if env_kwargs.get("continuous", False):
        raise ValueError("LunarLander reward generation requires discrete actions.")
    if method == "eureka" and env_kwargs.get("enable_wind") is not True:
        raise ValueError("The LunarLander Eureka prompt requires enable_wind=True.")
    if type(max_fix_attempts) is not int or max_fix_attempts < 1:
        raise ValueError("max_fix_attempts must be a positive integer.")
    system_prompt, user_prompt = build_reward_prompt(
        method, env_id, few_shot=few_shot, prev_best_code=prev_best_code,
        validation_report=validation_report, human_feedback=human_feedback,
    )

    max_attempts = 1 if response_file is not None else max_fix_attempts
    history: list[dict[str, Any]] = []
    log: dict[str, Any] = {
        "method": method,
        "mode": "refinement" if prev_best_code is not None else "initial",
        "env_id": env_id,
        "training_seed": training_seed,
        "few_shot": few_shot,
        "human_feedback": human_feedback,
        "max_attempts": max_attempts,
        "history": history,
    }
    if response_file is not None:
        if not response_file.is_file():
            raise FileNotFoundError(f"Offline response file not found: {response_file}")
        source = response_file.read_bytes()
        raw_response = source.decode("utf-8")
        log.update(
            source="file", response_file=str(response_file), response_sha256=sha256(source).hexdigest(),
        )

    log["prompt_sha256"] = write_reward_prompt(
        prompt_path or artifact_dir / "prompt.txt", system_prompt, user_prompt,
    )
    log_path = artifact_dir / "generation_log.json"
    if response_file is None:
        settings = LLMSettings()
        log.update(
            source="api", model=settings.model, temperature=None if settings.is_openai else settings.temperature,
            max_tokens=settings.max_tokens, reasoning_effort=settings.reasoning_effort,
        )

        if log_path.exists():
            previous = json.loads(log_path.read_bytes())
            if any(previous.get(k) != v for k, v in log.items() if k != "history"):
                raise ValueError(f"Cannot resume with different generation settings: {log_path}")
            history.extend(previous["history"])
            if not history or len(history) != previous["total_attempts"] or len(history) > max_attempts:
                raise ValueError(f"Inconsistent API attempt history: {log_path}")

    artifact_dir.mkdir(parents=True, exist_ok=True)
    messages: List[ChatCompletionMessageParam] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    active_reward_path = artifact_dir / "active_reward.py"

    def save_history() -> None:
        log.update(
            first_try_success=history[0]["is_valid"], total_attempts=len(history),
            is_valid=history[-1]["is_valid"], code_sha256=history[-1]["code_sha256"],
        )
        log_path.write_text(json.dumps(log, indent=4) + "\n", encoding="utf-8")

    for attempt in range(1, max_attempts + 1):
        attempt_resp_path = artifact_dir / f"attempt_{attempt}_response.md"
        attempt_code_path = artifact_dir / f"attempt_{attempt}_reward.py"
        approval = attempt_code_path.with_suffix(".sha256")
        if attempt <= len(history):
            entry = history[attempt - 1]
            raw_response = attempt_resp_path.read_bytes().decode("utf-8")
            code = attempt_code_path.read_bytes()
            if (
                entry["attempt"] != attempt
                or entry["code_sha256"] != sha256(code).hexdigest()
                or entry.get("response_sha256") != sha256(raw_response.encode()).hexdigest()
                or code != (extract_python_code(raw_response) + "\n").encode()
            ):
                raise ValueError(f"Archived API attempt changed: {attempt_code_path}")
        else:
            if response_file is None:
                if any(p.exists() for p in (attempt_resp_path, attempt_code_path, approval, active_reward_path)):
                    raise ValueError(f"Refusing to overwrite an existing API attempt in {artifact_dir}")
                budget = ApiBudget(experiment_dir or artifact_dir, settings.budget_usd) if settings.is_openai else None
                with settings.client() as client:
                    raw_response = _call_chat_with_backoff(
                        client, settings, messages, budget=budget, label=f"{artifact_dir}/attempt_{attempt}",
                    )
            code = (extract_python_code(raw_response) + "\n").encode("utf-8")
            attempt_resp_path.write_bytes(raw_response.encode("utf-8"))
            attempt_code_path.write_bytes(code)
            entry = dict(
                attempt=attempt, is_valid=None, error=None, code_file=attempt_code_path.name,
                code_sha256=sha256(code).hexdigest(), response_file=attempt_resp_path.name,
                response_sha256=sha256(raw_response.encode()).hexdigest(),
            )
            history.append(entry)
            if response_file is None:
                save_history()

        if entry["is_valid"] is None:
            if response_file is None:
                if not approval.is_file():
                    raise ReviewRequired(
                        f"Review {attempt_code_path} before execution. If trusted, write its SHA-256 "
                        f"{entry['code_sha256']} to {approval} and resume."
                    )
                if approval.read_text(encoding="utf-8").strip() != entry["code_sha256"]:
                    raise ValueError(f"Approval does not match {attempt_code_path}")
            try:
                reward_fn = load_reward_fn(attempt_code_path, reviewed_source=code)
                is_valid, error_msg = validate_reward_fn(reward_fn, env_id, env_kwargs, seed=training_seed)
            except Exception as exc:
                is_valid = False
                error_msg = f"{type(exc).__name__}: {exc}"
            entry.update(is_valid=is_valid, error=error_msg)
            save_history()
            if is_valid:
                active_reward_path.write_bytes(code)
                print(f"[{method}] Validation PASSED! Active reward saved to: {active_reward_path}")
                return active_reward_path
        elif entry["is_valid"]:
            raise ValueError(f"Already validated API reward in {artifact_dir}. Check active_reward.py.")

        if attempt == max_attempts:
            break
        # Never forward a local exception, traceback or validation output to the provider.
        prompt_mod = get_reward_prompt_module(method, env_id)
        messages.append({"role": "assistant", "content": raw_response})
        messages.append({
            "role": "user",
            "content": prompt_mod.build_execution_error_prompt("Reward failed local validation."),
        })

    raise InvalidReward(
        f"Failed to generate a valid {method} function after {max_attempts} attempts. "
        f"Check saved attempts in: {artifact_dir}"
    )
