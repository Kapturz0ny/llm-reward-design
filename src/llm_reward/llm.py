import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from openai import APIConnectionError, APITimeoutError, InternalServerError, OpenAI, RateLimitError
from openai.types.chat import ChatCompletionMessageParam
from openai.types.shared_params import ReasoningEffort
from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from llm_reward.prompts import get_text2reward_prompt_module
from llm_reward.rewards import load_reward_fn, validate_reward_fn


class LLMSettings(BaseSettings):
    """Pydantic-validated LLM configuration loaded automatically from .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="LLM_",
        extra="ignore",
    )

    api_key: SecretStr = Field(default=SecretStr(""), description="API key for LLM provider.")
    base_url: str = Field(default="https://api.openai.com/v1", description="API base URL.")
    model: str = Field(default="gemini-4-hydrogen", description="LLM model name.")
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(default=8192, gt=0)
    reasoning_effort: Optional[ReasoningEffort] = Field(
        default="medium",
        description="Reasoning effort level ('low', 'medium', 'high'). Maps to Gemini thinking_level.",
    )

    @field_validator("api_key")
    @classmethod
    def check_api_key_not_empty(cls, v: SecretStr) -> SecretStr:
        val = v.get_secret_value().strip()
        if not val or val == "your_api_key_here":
            raise ValueError(
                "LLM_API_KEY is missing or invalid. Please set a valid key in your .env file."
            )
        return v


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
    max_api_retries: int = 5,
) -> str:
    """Calls OpenAI-compatible chat completions with exponential backoff on transient or empty responses."""
    delay = 3.0
    for api_attempt in range(1, max_api_retries + 1):
        try:
            if settings.reasoning_effort is not None:
                response = client.chat.completions.create(
                    model=settings.model,
                    messages=messages,
                    temperature=settings.temperature,
                    max_tokens=settings.max_tokens,
                    reasoning_effort=settings.reasoning_effort,
                )
            else:
                response = client.chat.completions.create(
                    model=settings.model,
                    messages=messages,
                    temperature=settings.temperature,
                    max_tokens=settings.max_tokens,
                )

            choice = response.choices[0] if response.choices else None
            content = choice.message.content if choice and choice.message else None
            if not content or not content.strip():
                finish_reason = choice.finish_reason if choice else "unknown"
                raise ValueError(
                    f"LLM returned empty content (finish_reason='{finish_reason}')."
                )
            return content
        except (
            InternalServerError,
            RateLimitError,
            APIConnectionError,
            APITimeoutError,
            ValueError,
        ) as exc:
            if api_attempt == max_api_retries:
                raise
            print(
                f"[LLM API] Retryable error ({type(exc).__name__}: {exc}). "
                f"Retrying in {delay:.0f}s ({api_attempt}/{max_api_retries})..."
            )
            time.sleep(delay)
            delay *= 2.0

    raise RuntimeError("Unreachable API retry state.")


def generate_text2reward(
    env_id: str,
    env_kwargs: Dict[str, Any],
    artifact_dir: Path,
    few_shot: bool = False,
    max_fix_attempts: int = 3,
    prev_best_code: Optional[str] = None,
    validation_report: Optional[str] = None,
    human_feedback: Optional[str] = None,
    prompt_path: Optional[Path] = None,
) -> Path:
    """
    Runs Text2Reward generation (initial Round 0 or refinement Round >= 1)
    with automatic execution validation & error self-repair.
    """
    settings = LLMSettings()
    client = OpenAI(
        api_key=settings.api_key.get_secret_value(),
        base_url=settings.base_url,
    )

    prompt_mod = get_text2reward_prompt_module(env_id)
    is_refinement = prev_best_code is not None and validation_report is not None

    if is_refinement:
        user_prompt = prompt_mod.build_refinement_prompt(
            prev_code=prev_best_code,
            validation_report=validation_report,
            human_feedback=human_feedback,
        )
    else:
        user_prompt = prompt_mod.build_prompt(few_shot=few_shot)

    artifact_dir.mkdir(parents=True, exist_ok=True)

    target_prompt_path = prompt_path if prompt_path is not None else (artifact_dir / "prompt.txt")
    if not target_prompt_path.exists():
        target_prompt_path.parent.mkdir(parents=True, exist_ok=True)
        target_prompt_path.write_text(
            f"=== SYSTEM ===\n{prompt_mod.SYSTEM_PROMPT}\n\n=== USER ===\n{user_prompt}\n",
            encoding="utf-8",
        )

    messages: List[ChatCompletionMessageParam] = [
        {"role": "system", "content": prompt_mod.SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]

    active_reward_path = artifact_dir / "active_reward.py"
    history: List[Dict[str, Any]] = []
    mode_label = "refinement" if is_refinement else f"initial(few_shot={few_shot})"

    for attempt in range(1, max_fix_attempts + 1):
        print(
            f"[Text2Reward] Generating ({mode_label}) with '{settings.model}' "
            f"(attempt {attempt}/{max_fix_attempts})..."
        )
        raw_response = _call_chat_with_backoff(client, settings, messages)
        code = extract_python_code(raw_response)

        attempt_resp_path = artifact_dir / f"attempt_{attempt}_response.md"
        attempt_code_path = artifact_dir / f"attempt_{attempt}_reward.py"
        attempt_resp_path.write_text(raw_response + "\n", encoding="utf-8")
        attempt_code_path.write_text(code + "\n", encoding="utf-8")

        try:
            reward_fn = load_reward_fn(attempt_code_path)
            is_valid, error_msg = validate_reward_fn(reward_fn, env_id, env_kwargs)
        except Exception as exc:
            is_valid = False
            error_msg = f"{type(exc).__name__}: {exc}"

        history.append(
            {
                "attempt": attempt,
                "is_valid": is_valid,
                "error": error_msg,
                "code_file": attempt_code_path.name,
                "response_file": attempt_resp_path.name,
            }
        )

        if is_valid:
            active_reward_path.write_text(code + "\n", encoding="utf-8")
            log_path = artifact_dir / "generation_log.json"
            with log_path.open("w", encoding="utf-8") as f:
                json.dump(
                    {
                        "method": "text2reward",
                        "mode": "refinement" if is_refinement else "initial",
                        "env_id": env_id,
                        "model": settings.model,
                        "temperature": settings.temperature,
                        "reasoning_effort": settings.reasoning_effort,
                        "few_shot": few_shot,
                        "human_feedback": human_feedback,
                        "first_try_success": attempt == 1,
                        "total_attempts": attempt,
                        "history": history,
                    },
                    f,
                    indent=4,
                )
            print(f"[Text2Reward] Validation PASSED! Active reward saved to: {active_reward_path}")
            return active_reward_path

        print(f"[Text2Reward] Validation failed on attempt {attempt}. Sending traceback to LLM...")
        messages.append({"role": "assistant", "content": raw_response})
        messages.append(
            {
                "role": "user",
                "content": prompt_mod.build_execution_error_prompt(error_msg or "Unknown error"),
            }
        )

    raise RuntimeError(
        f"Failed to generate a valid Text2Reward function after {max_fix_attempts} attempts. "
        f"Check saved attempts in: {artifact_dir}"
    )
