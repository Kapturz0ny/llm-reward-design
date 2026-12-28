"""Code-conditioned reward generation for discrete LunarLander-v3."""

import ast
import hashlib
import inspect
from textwrap import dedent

from gymnasium.envs.box2d import lunar_lander

from llm_reward.prompts.t2r_lunar_lander import (
    SYSTEM_PROMPT,
    TASK_INSTRUCTION,
    build_execution_error_prompt,
)

__all__ = ["SYSTEM_PROMPT", "build_prompt", "build_refinement_prompt", "build_execution_error_prompt"]

# Reviewed Gymnasium 1.4.0 statements through the observation assignment. Recheck
# the excerpt before accepting upstream changes, even inside the engine branches.
_STEP_PREFIX_SHA256 = "1d09dd7c191c22eb7a45ed59929300548b03f461c860788489f3397035bbda0c"


def _environment_code() -> str:
    try:
        source = inspect.getsource(lunar_lander.LunarLander.step)
        tree = ast.parse(dedent(source))
    except (OSError, TypeError, SyntaxError) as exc:
        raise RuntimeError("Cannot read LunarLander.step for the Eureka prompt.") from exc

    if (
        len(tree.body) != 1
        or not isinstance(tree.body[0], ast.FunctionDef)
        or tree.body[0].name != "step"
    ):
        raise RuntimeError("Unexpected LunarLander.step definition.")
    body = tree.body[0].body
    states = [
        i for i, stmt in enumerate(body)
        if isinstance(stmt, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "state" for t in stmt.targets)
    ]
    if len(states) != 1:
        raise RuntimeError("Expected exactly one state assignment in LunarLander.step.")
    excerpt = ast.Module(body=body[:states[0] + 1], type_ignores=[])
    if hashlib.sha256(ast.dump(excerpt).encode()).hexdigest() != _STEP_PREFIX_SHA256:
        raise RuntimeError("LunarLander.step changed. Review the Eureka excerpt before generation.")

    # Unparsing removes comments. Exclude decorative exhaust particles as well.
    excerpt.body = [stmt for stmt in excerpt.body if not isinstance(stmt, ast.Assert)]
    for branch in excerpt.body:
        if isinstance(branch, ast.If):
            branch.body = [
                stmt for stmt in branch.body
                if not (
                    isinstance(stmt, ast.If)
                    and ast.unparse(stmt.test) == "self.render_mode is not None"
                )
            ]
    names = sorted({n.id for n in ast.walk(excerpt) if isinstance(n, ast.Name) and n.id.isupper()})
    constants = [f"{name} = {getattr(lunar_lander, name)!r}" for name in names]
    return "\n".join([*constants, "", ast.unparse(excerpt)])


def build_prompt(few_shot: bool = False) -> str:
    if few_shot:
        raise ValueError("Eureka uses environment code and does not support few_shot=True.")
    return (
        f"Design a dense reward for PPO in LunarLander-v3. {TASK_INSTRUCTION}\n\n"
        "The following excerpt comes from Gymnasium's LunarLander.step. "
        "For this task self.continuous is False and self.enable_wind is True.\n"
        f"```python\n{_environment_code()}\n```\n\n"
        "prev_obs and obs are float32 NumPy arrays of shape (8,) containing state before and "
        "after the Discrete(4) action (integer 0–3). terminated marks a crash, leaving the "
        "screen or a complete stop. truncated marks the 1000-step time limit.\n"
        "Return a single ```python``` block with a standalone function of this exact signature.\n"
        "def compute_reward(prev_obs: np.ndarray, action: int, obs: np.ndarray, "
        "terminated: bool, truncated: bool) -> dict[str, float]:\n"
        "Use only those inputs. You have no access to self or environment globals. "
        "Import numpy as np and optionally math. No other imports. Return a non-empty "
        "dictionary of named components with finite Python float values on every step, "
        "including the last. The training reward is sum(components.values())."
    )


def build_refinement_prompt(
    prev_code: str,
    validation_report: str,
    human_feedback: str | None = None,
) -> str:
    sections = [
        build_prompt(),
        f"Previous round's selected function\n```python\n{prev_code.strip()}\n```",
        f"Validation results and component statistics\n{validation_report}",
    ]
    if human_feedback:
        sections.append(f"Human feedback\n{human_feedback.strip()}")
    sections.append(
        "Improve task success using this feedback. Check for dominant, inactive or misleading "
        "components and revise or replace them. Return the complete revised function."
    )
    return "\n\n".join(sections)
