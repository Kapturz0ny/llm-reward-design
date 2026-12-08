TASK_INSTRUCTION = (
    "Safely pilot the 2D lunar lander under horizontal wind and rotational turbulence "
    "to decelerate, stay upright, and come to a complete rest on the flat landing pad "
    "between the two flags (x in [-0.2, 0.2], y = 0.0) with both legs touching the ground."
)

ENVIRONMENT_ABSTRACTION = """```python
class BaseEnv:
    '''
    2D Lunar Lander physics environment with horizontal wind and rotational turbulence.
    At every step, `compute_reward` receives `prev_obs`, `action`, `obs`, `terminated`, `truncated`.
    Both `prev_obs` and `obs` are 1D numpy arrays of shape (8,) and dtype float32,
    corresponding to the LanderState attributes below.
    '''
    lander_prev: LanderState   # State before taking `action` (encoded in `prev_obs`)
    lander: LanderState        # State after taking `action` (encoded in `obs`)
    pad: LandingPad            # Target landing pad geometry
    action: ActionSpace        # Discrete engine command applied at this step
    terminated: bool           # True if lander crashed, flew out of bounds (|x| >= 1.0), or came to a complete rest
    truncated: bool            # True if the 1000-step time limit was reached while still active


class LandingPad:
    center_x: float = 0.0      # Horizontal center of the landing pad
    ground_y: float = 0.0      # Vertical ground height of the landing pad
    half_width: float = 0.2    # Flags are located at x = -0.2 and x = +0.2


class LanderState:
    x: float                   # obs[0]: horizontal position (0.0 is pad center; screen bounds [-1.0, 1.0])
    y: float                   # obs[1]: vertical height above pad (0.0 is ground; starts around y ~ 1.4)
    vx: float                  # obs[2]: horizontal velocity
    vy: float                  # obs[3]: vertical velocity (negative when descending)
    angle: float               # obs[4]: tilt angle theta in radians (0.0 is perfectly upright)
    angular_vel: float         # obs[5]: angular velocity omega
    left_leg_contact: float    # obs[6]: 1.0 if left leg is touching ground, else 0.0
    right_leg_contact: float   # obs[7]: 1.0 if right leg is touching ground, else 0.0


class ActionSpace:
    '''Discrete(4) engine controls:'''
    DO_NOTHING: int = 0        # No engine fired (zero fuel cost)
    LEFT_ENGINE: int = 1       # Fires left thruster (pushes right, rotates clockwise; low fuel cost)
    MAIN_ENGINE: int = 2       # Fires main bottom thruster (pushes upward; high fuel cost)
    RIGHT_ENGINE: int = 3      # Fires right thruster (pushes left, rotates counter-clockwise; low fuel cost)
```"""

FEW_SHOT_EXAMPLE = """An example from another control task:
Tasks to be fulfilled: Keep the inverted pendulum pole upright while centering the cart near x = 0.0.
Corresponding reward function:
```python
import numpy as np


def compute_reward(
    prev_obs: np.ndarray,
    action: int,
    obs: np.ndarray,
    terminated: bool,
    truncated: bool,
) -> dict[str, float]:
    # Extract cart and pole state from observation vectors
    cart_x, cart_vx = float(obs[0]), float(obs[1])
    pole_angle, pole_vel = float(obs[2]), float(obs[3])
    prev_angle = float(prev_obs[2])

    # Stage 1: Smooth shaping for keeping the pole upright and centered
    upright_reward = 1.0 - np.tanh(5.0 * abs(pole_angle))
    center_reward = 0.5 * (1.0 - np.tanh(1.0 * abs(cart_x)))

    # Progress term encouraging angle reduction compared to previous step
    angle_progress = 2.0 * (abs(prev_angle) - abs(pole_angle))

    # Stage 2: Staged bonus when well-stabilized near the center
    if abs(pole_angle) < 0.05 and abs(cart_x) < 0.2:
        stability_stage_reward = 1.0 - np.tanh(2.0 * (abs(pole_vel) + abs(cart_vx)))
    else:
        stability_stage_reward = 0.0

    # Regularize excessive angular velocity
    vel_penalty = -0.05 * (pole_vel ** 2)

    # Terminal penalty for dropping the pole (excluding timeout truncation)
    failure_penalty = -10.0 if (terminated and not truncated) else 0.0

    return {
        "upright_reward": float(upright_reward),
        "center_reward": float(center_reward),
        "angle_progress": float(angle_progress),
        "stability_stage_reward": float(stability_stage_reward),
        "vel_penalty": float(vel_penalty),
        "failure_penalty": float(failure_penalty),
    }
```"""

SYSTEM_PROMPT = (
    "You are an expert in robotics, reinforcement learning, and Python code generation. "
    "You write clean, bug-free, dense shaped reward functions for RL agents."
)


def build_prompt(few_shot: bool = False) -> str:
    """Builds the complete Text2Reward user prompt for LunarLander-v3."""
    sections = [
        (
            "We are going to use a 2D Lunar Lander to complete a landing task. "
            "The action space of the lander is `Discrete(4)` (integers 0, 1, 2, 3). "
            "Now I want you to help me write a dense reward function for reinforcement learning (PPO). "
            "I'll give you the Pythonic abstraction of the environment observations and actions.\n\n"
            "Typically, the reward function of a control and landing task consists of these following parts:\n"
            "1. distance and progress between the lander and the target landing pad\n"
            "2. attitude, upright alignment, and velocity stability (especially near the pad)\n"
            "3. regularization of engine/fuel usage\n"
            "4. [optional] extra constraints implied by the task instruction "
            "(e.g., leg contacts, discouraging endless hovering, and terminal landing vs. crash outcomes)"
        ),
        f"Environment abstraction:\n{ENVIRONMENT_ABSTRACTION}",
        (
            "Additional knowledge:\n"
            "1. A staged reward could make the training more stable; you can write them in a nested if-else statement.\n"
            "2. You may ONLY import `math` and `numpy as np`. Functions like `np.hypot`, `np.tanh`, "
            "`np.clip`, and `np.exp` are useful for smooth, well-bounded reward shaping.\n"
            "3. Access state values directly via indexing `obs[i]` and `prev_obs[i]` (do NOT assume `self` exists).\n"
            "4. Since `terminated=True` occurs for both a crash and a safe complete stop, distinguish them "
            "using position (`x`, `y`), speeds (`vx`, `vy`), `angle`, and leg contacts (`obs[6]`, `obs[7]`).\n"
            "5. Every component value in the returned dictionary must be a finite Python `float` (no NaN or Inf), "
            "and the environment will compute the total step reward as `sum(components.values())`."
        ),
    ]

    if few_shot:
        sections.append(FEW_SHOT_EXAMPLE)

    sections.append(
        f"I want you to fulfill the following task: {TASK_INSTRUCTION}\n"
        "1. please think step by step and tell me what does this task mean;\n"
        "2. then write a Python function inside a ```python ... ``` block with the exact signature:\n"
        "   `def compute_reward(prev_obs: np.ndarray, action: int, obs: np.ndarray, "
        "terminated: bool, truncated: bool) -> dict[str, float]:`\n"
        "   that returns a non-empty dictionary mapping descriptive component names (str) to finite floats;\n"
        "3. When writing code, you can also add some comments as your thoughts."
    )

    return "\n\n".join(sections)


def build_execution_error_prompt(error_traceback: str) -> str:
    """Follow-up prompt for Section 2.2 'Reducing error with code execution'."""
    return (
        "When executing your generated reward code in the environment, it raised the following error:\n"
        f"```\n{error_traceback}\n```\n"
        "Please analyze the cause of the error and return the corrected complete Python implementation "
        "of `compute_reward` inside a ```python ... ``` block."
    )


def build_refinement_prompt(
    prev_code: str,
    validation_report: str,
    human_feedback: str | None = None,
) -> str:
    """
    Builds the iterative refinement prompt combining:
    - The previous best reward function code,
    - Automatic validation & reward component statistics (Eureka-style reflection),
    - Optional human-in-the-loop observation after watching the rollout video (Text2Reward Sec. 2.3).
    """
    sections = [
        "We trained a PPO agent from scratch in LunarLander-v3 using the previous best reward function shown below:",
        f"```python\n{prev_code.strip()}\n```",
        f"Environment abstraction (for reference):\n{ENVIRONMENT_ABSTRACTION}",
        f"After training, the agent achieved the following validation metrics and reward component statistics:\n\n{validation_report}",
    ]

    if human_feedback:
        sections.append(
            "### Human Observation & Feedback (after watching the trained agent's rollout video):\n"
            f'"{human_feedback.strip()}"'
        )

    sections.append(
        "### Your Task for This Refinement Round:\n"
        "1. Carefully analyze the validation metrics, episode length, component magnitudes/shares, "
        "and any human feedback above. Identify specific failure modes, reward hacking "
        "(e.g. diving fast to end penalties, endless hovering, over-penalizing fuel/velocity, "
        "or unreachable terminal conditions), or scale imbalances between components.\n"
        "2. Propose concrete improvements to the reward structure, conditions, and component weights.\n"
        "3. Write the improved complete Python implementation inside a ```python ... ``` block "
        "with the exact signature:\n"
        "   `def compute_reward(prev_obs: np.ndarray, action: int, obs: np.ndarray, "
        "terminated: bool, truncated: bool) -> dict[str, float]:`\n"
        "   Remember: only import `math` and `numpy as np`, and return finite floats in a non-empty dict."
    )

    return "\n\n".join(sections)
