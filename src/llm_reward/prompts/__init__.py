from types import ModuleType


def get_reward_prompt_module(method: str, env_id: str) -> ModuleType:
    """Select the environment context for reward generation and repair."""
    if env_id != "LunarLander-v3":
        raise ValueError(f"No reward prompt for '{env_id}'. Supported environment: LunarLander-v3.")
    if method == "text2reward":
        from llm_reward.prompts import t2r_lunar_lander

        return t2r_lunar_lander
    if method == "eureka":
        from llm_reward.prompts import eureka_lunar_lander

        return eureka_lunar_lander
    raise ValueError(f"Unknown generation method '{method}'. Expected 'text2reward' or 'eureka'.")
