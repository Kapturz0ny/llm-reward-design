from types import ModuleType
from typing import Dict

from llm_reward.prompts import t2r_lunar_lander

TEXT2REWARD_PROMPTS: Dict[str, ModuleType] = {
    "LunarLander-v3": t2r_lunar_lander,
}


def get_text2reward_prompt_module(env_id: str) -> ModuleType:
    """Returns the Text2Reward prompt module dedicated to the given environment."""
    if env_id not in TEXT2REWARD_PROMPTS:
        available = ", ".join(TEXT2REWARD_PROMPTS.keys())
        raise ValueError(
            f"No Text2Reward prompt module found for '{env_id}'. Available: {available}"
        )
    return TEXT2REWARD_PROMPTS[env_id]