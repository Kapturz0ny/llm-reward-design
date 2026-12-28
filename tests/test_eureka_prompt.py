import ast
import inspect
from unittest.mock import patch

import pytest
from gymnasium.envs.box2d import lunar_lander

from llm_reward.prompts import eureka_lunar_lander as eureka
from llm_reward.prompts import t2r_lunar_lander as t2r


def test_initial_and_refinement_share_goal_code_and_contract() -> None:
    initial = eureka.build_prompt()
    refined = eureka.build_refinement_prompt("previous_code", "landing_stats", "user_feedback")
    for prompt in (initial, refined):
        assert t2r.TASK_INSTRUCTION in prompt
        assert t2r.ENVIRONMENT_ABSTRACTION not in prompt
        assert t2r.FEW_SHOT_EXAMPLE not in prompt
        assert "float32" in prompt
        assert "(8,)" in prompt
        assert "Discrete(4)" in prompt
        assert (
            "def compute_reward(prev_obs: np.ndarray, action: int, obs: np.ndarray, "
            "terminated: bool, truncated: bool) -> dict[str, float]:"
        ) in prompt
        snippet = prompt.split("```python\n", 1)[1].split("```", 1)[0]
        assert f"FPS = {lunar_lander.FPS}" in snippet
        assert "self.lander.ApplyForceToCenter" in snippet
        assert "self.lander.ApplyTorque" in snippet
        assert "action == 2" in snippet
        assert "action in [1, 3]" in snippet
        assert "self.world.Step" in snippet
        assert "self.legs[1].ground_contact" in snippet
        for name in ("reward", "shaping", "terminated", "heuristic", "_create_particle"):
            assert name not in snippet
        observation = ast.parse(snippet).body[-1]
        assert isinstance(observation, ast.Assign)
        assert observation.targets[0].id == "state"
        assert len(observation.value.elts) == 8

    for marker in ("previous_code", "landing_stats", "user_feedback"):
        assert marker in refined
        assert marker not in initial
    assert "example_error" in eureka.build_execution_error_prompt("example_error")


def test_ignores_comments_and_everything_after_state() -> None:
    expected = eureka.build_prompt()
    source = inspect.getsource(lunar_lander.LunarLander.step)
    edited = source.replace("state = [", "# hidden hint\n        state = [").replace(
        "reward = 0", "reward = secret_formula()"
    )
    assert "secret_formula()" in edited
    with patch.object(inspect, "getsource", return_value=edited):
        assert eureka.build_prompt() == expected


def test_refuses_unavailable_code() -> None:
    with patch.object(inspect, "getsource", side_effect=OSError("source missing")):
        with pytest.raises(RuntimeError, match="Cannot read LunarLander.step"):
            eureka.build_prompt()


@pytest.mark.parametrize("extra", [None, "state = None", "score = hidden_formula()"])
def test_refuses_unreviewed_code(extra: str | None) -> None:
    source = inspect.getsource(lunar_lander.LunarLander.step)
    changed = "def step(self, action): pass"
    if extra is not None:
        changed = source.replace("state = [", f"{extra}\n        state = [")
    with patch.object(inspect, "getsource", return_value=changed):
        with pytest.raises(RuntimeError, match="LunarLander.step"):
            eureka.build_refinement_prompt("previous_code", "landing_stats")


def test_rejects_few_shot() -> None:
    with pytest.raises(ValueError, match="few_shot"):
        eureka.build_prompt(few_shot=True)
