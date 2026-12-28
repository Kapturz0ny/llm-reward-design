"""Verify local OpenAI settings. Only --live sends a single paid request."""

import argparse
from pathlib import Path

from llm_reward.api_budget import ApiBudget
from llm_reward.llm import LLMSettings, _call_chat_with_backoff


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Send one short request without retries.")
    args = parser.parse_args()
    settings = LLMSettings()
    if not settings.is_openai:
        parser.error("Expected the standard OpenAI endpoint.")
    print(f"Local settings OK. Model {settings.model}, experiment limit ${settings.budget_usd:g}.")
    if not args.live:
        return

    settings.max_tokens = min(settings.max_tokens, 32)
    settings.reasoning_effort = "none"
    budget = ApiBudget(Path("results/openai_check"), min(settings.budget_usd, 0.01))
    with settings.client() as client:
        result = _call_chat_with_backoff(
            client, settings, [{"role": "user", "content": "Reply only with OK."}],
            budget=budget, label="check", max_attempts=1,
        )
    if result.strip() != "OK":
        raise RuntimeError("The API responded with unexpected content.")
    print("API check OK.")


if __name__ == "__main__":
    main()
