# LLM Reward Design

Automated reward function design for Reinforcement Learning using Large Language Models (PPO, Stable-Baselines3, Gymnasium).

## 1. Installation

Make sure you have [uv](https://docs.astral.sh/uv/) installed, then sync the environment and configure your LLM credentials:

```bash
uv sync
cp .env.example .env
```

*(Note: On Linux, if `box2d` requires compilation, install `swig` and `build-essential` via `apt`.)*

## 2. Configuration

### LLM Settings (`.env`)

Configure the OpenAI-compatible API endpoint (validated via Pydantic):

- `LLM_API_KEY`, `LLM_BASE_URL`, `LLM_MODEL` — provider credentials and model ID.
- `LLM_TEMPERATURE`, `LLM_MAX_TOKENS`, `LLM_REASONING_EFFORT` — sampling and thinking settings (`low` / `medium` / `high`).

### Experiment Config (`configs/lunar_lander.yaml`)

- **General:** `experiment_name` (output folder name), `seed`, `total_timesteps`, `eval_freq`, `n_eval_episodes`.
- **`env`:**
  - `reward_type`: `"expert"` (original dense reward), `"sparse"` (0/1 goal reward), or `"text2reward"` (LLM-generated reward).
  - `reward_file`: optional path to an existing reward `.py` file (`null` auto-generates/resolves it).
  - `n_envs`, `norm_obs`, `norm_reward`, and `kwargs` (environment physics such as wind/turbulence).
- **`text2reward`:**
  - `n_rounds`: total rounds (`round_0` initial proposals + refinement rounds).
  - `n_candidates`: number of candidate rewards generated and trained per round.
  - `human_in_the_loop`: if `true`, pauses after each round to let you watch the winner's video and enter feedback alongside automatic metrics.
  - `few_shot`: `false` (zero-shot) or `true` (includes an example from another control task).
  - `max_fix_attempts`: automatic retries to repair syntax/runtime validation errors.
  - `val_episodes` & `val_seed`: dedicated validation pool used during the loop (separate from the test pool).
- **`ppo`:** PPO hyperparameters (`policy`, `device`, `learning_rate`, `n_steps`, `batch_size`, `n_epochs`, `gamma`, `gae_lambda`, `ent_coef`).
- **`eval`:** `checkpoint` (`"best"` or `"final"`), `n_episodes`, `seed` (held-out test pool), `record_video`, and `video_episodes`.

## 3. Usage

```bash
# Activate virtual environment
source .venv/bin/activate

# Single training run (expert / sparse / single text2reward)
python3 scripts/train.py --config configs/lunar_lander.yaml

# Evaluate trained agent vs Random baseline (and record videos)
python3 scripts/evaluate.py --config configs/lunar_lander.yaml

# Iterative Text2Reward loop (multi-round, multi-candidate + optional human feedback)
python3 scripts/run_t2r_loop.py --config configs/lunar_lander.yaml

# Monitor training in TensorBoard
tensorboard --logdir results/
```

Trained checkpoints are saved to `models/<experiment_name>/`, while metrics, logs, generated reward files, code diffs (`.patch`), and `.mp4` videos are saved to `results/<experiment_name>/`.

### LunarLander wind pilot

The first experiment in [the project plan](docs/dokumentacja_wstepna.pdf) compares expert-reward PPO with a uniform random policy. Run it from the repository root after installation. It runs locally on CPU without LLM credentials.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --locked --python 3.11.14 python scripts/run_lunar_pilot.py --config configs/lunar_pilot.yaml
```

The pilot trains a fresh PPO policy for each wind strength and evaluates its final checkpoint and the random policy on the same 20 pilot seeds. A successful landing requires a safe stop with the lander's center between the flags and both legs touching the ground. The report in `results/lunar_wind_pilot_v1/pilot.json` includes the seeds, original environment returns, landing outcomes, and training times. To keep results from multiple runs, give each run its own `experiment_name` in the YAML file. See the [pilot results](docs/pilot_lunar_lander.md).
