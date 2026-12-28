# LLM Reward Design

Automated reward function design for Reinforcement Learning using Large Language Models (PPO, Stable-Baselines3, Gymnasium).

## 1. Installation

Install [uv](https://docs.astral.sh/uv/) and sync the environment. Only API generation requires credentials.

```bash
uv sync --locked --python 3.11.14
.venv/bin/python -m pytest -q tests
# Optional for API generation. Keep your existing .env or choose ONE template.
# Gemini: cp -n .env.example .env
# OpenAI: cp -n .env.openai.example .env
# After creating the file: chmod 600 .env
```

*(Note: On Linux, if `box2d` requires compilation, install `swig` and `build-essential` via `apt`.)*

## 2. Configuration

### LLM Settings (`.env`)

Existing Gemini users can keep their `.env`. The [Gemini template](.env.example)
retains the original Google endpoint, `LLM_API_KEY`, `LLM_MODEL`,
`LLM_TEMPERATURE`, token limit and reasoning effort. If the Google endpoint is
configured and the model is omitted, the previous default `gemini-4-hydrogen`
applies. Select a model available to your account. The endpoint determines which
key is used even if both keys are present.

For OpenAI, use the [OpenAI template](.env.openai.example) and set `OPENAI_API_KEY` in the ignored `.env` file. The default is
`gpt-6-luna` with medium reasoning and up to 8192 completion tokens including
reasoning. Change these with `LLM_MODEL`, `LLM_REASONING_EFFORT` and
`LLM_MAX_TOKENS`. The standard OpenAI endpoint also accepts the existing
`LLM_API_KEY` when `OPENAI_API_KEY` is absent or a placeholder.

```bash
# Check settings locally, without sending a request
.venv/bin/python scripts/check_openai.py
# Optional paid check. Sends only "Reply only with OK." once, up to 32 output tokens
.venv/bin/python scripts/check_openai.py --live
```

**OpenAI cost control.** `LLM_BUDGET_USD` defaults to 5 per experiment directory.
The live check has a separate cumulative ceiling of $0.01 under `results/openai_check/`.
Before each request, including retries and code repairs, the project reserves a
conservative input estimate (UTF-8 bytes plus message overhead) and the maximum
completion cost. It then uses reported input, cache and completion counts to
estimate the cost at standard text rates. Unconfirmed calls retain their full
reservation. The SQLite table `requests` in `results/<experiment_name>/api_usage.sqlite3`
records each attempt. Costs are in billionths of a dollar. Resuming shares this
ledger across all rounds and candidates. The loop refuses to overwrite a ledger.

This is a local estimate. It cannot enforce an account-wide cap, cover other
clients, or detect price changes. New experiment names have separate budgets.
The supported OpenAI rates in `src/llm_reward/api_budget.py` cover
[GPT-6 Luna](https://developers.openai.com/api/docs/models/gpt-6-luna) and
[GPT-5.4 mini](https://developers.openai.com/api/docs/models/gpt-5.4-mini)
(including `gpt-5.4-mini-2026-03-17`). Unpriced OpenAI models fail before a request.

Other OpenAI-compatible providers require explicit `LLM_BASE_URL`, `LLM_MODEL`
and `LLM_API_KEY`. Their existing sampling option `LLM_TEMPERATURE` still applies.
The OpenAI budget and `OPENAI_API_KEY` do not apply to those providers.

### Experiment configurations

The original [lunar_lander.yaml](configs/lunar_lander.yaml) remains the CLI default.
It preserves the original experiment name, eight training environments and best checkpoint.
Provider choice is independent of the experiment YAML.

Use [lunar_text2reward.yaml](configs/lunar_text2reward.yaml) for Text2Reward or [lunar_eureka.yaml](configs/lunar_eureka.yaml) for Eureka. Both use the same PPO settings, wind, checkpoint and episode pools. Their search budgets differ. Match the number of rounds and candidates before comparing methods.

- **General:** `experiment_name` (output folder name), `seed`, `total_timesteps`, `eval_freq`, `n_eval_episodes`.
- **`env`:**
  - `reward_type` selects `expert` (original reward), `sparse` (0/1 goal reward), `text2reward` (from an interface description) or `eureka` (from environment code).
  - `reward_file`: optional path to an existing reward `.py` file (`null` auto-generates/resolves it).
  - `n_envs`, `norm_obs`, `norm_reward`, and `kwargs` (environment physics such as wind/turbulence).
- **`text2reward` or `eureka`** depending on the selected method
  - `n_rounds`: total rounds (`round_0` initial proposals + refinement rounds).
  - `n_candidates`: number of candidate rewards generated and trained per round.
  - `human_in_the_loop`: if `true`, pauses after each round to let you watch the winner's video and enter feedback alongside automatic metrics.
  - `few_shot` adds an example from another control task when enabled for Text2Reward.
  - `max_fix_attempts` limits the total number of API generation attempts per candidate, including the first response.
  - `val_episodes` & `val_seed`: dedicated validation pool used during the loop (separate from the test pool).
- **`ppo`:** PPO hyperparameters (`policy`, `device`, `learning_rate`, `n_steps`, `batch_size`, `n_epochs`, `gamma`, `gae_lambda`, `ent_coef`).
- **`eval`:** `checkpoint` (`"best"` or `"final"`), `n_episodes`, `seed` (held-out test pool), `record_video`, and `video_episodes`.

## 3. Usage

The [LunarLander configuration](configs/lunar_text2reward.yaml) uses the longer pilot's settings for wind power 15. Four environments collect 4,096 steps per PPO update. A budget of 600,000 steps gives 147 updates and 602,112 actual steps. Compare the final checkpoints so every policy gets the same number of updates. The optional `best` checkpoint is selected by the active training reward, which differs across variants.

### Single policies and baselines

Give each training run a separate `experiment_name`. To train without an LLM, copy the configuration and set `env.reward_type` to `expert` or `sparse`. Keep the same training seed, PPO settings and validation episodes across rewards. The example below creates the expert copy locally in `results/`.

```bash
source .venv/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

# Random policy on the validation pool, no training or credentials needed
python3 scripts/evaluate.py --config configs/lunar_text2reward.yaml --random --validation

# Train a single agent and score it on the same validation episodes
python3 - <<'PYTHON'
from pathlib import Path
import yaml
cfg = yaml.safe_load(Path("configs/lunar_eureka.yaml").read_text())
cfg["experiment_name"] = "lunar_expert_demo"
cfg["env"]["reward_type"] = "expert"
Path("results").mkdir(exist_ok=True)
Path("results/lunar_expert.yaml").write_text(yaml.safe_dump(cfg))
PYTHON
python3 scripts/train.py --config results/lunar_expert.yaml
python3 scripts/evaluate.py --config results/lunar_expert.yaml --validation
```

### Text2Reward and Eureka

The loop calls the configured LLM and trains a fresh policy for each candidate. Use a separate experiment name for the loop. It ranks candidates by validation success rate and breaks ties with the original Gymnasium return. After code review, the generated reward runs a short check on the training seed before training starts. When resuming with `--resume`, keep the same seed pools so cached validation scores remain comparable.

```bash
# Paid generation. Choose one configuration and use a fresh experiment name.
python3 scripts/run_t2r_loop.py --config configs/lunar_eureka.yaml
python3 scripts/run_t2r_loop.py --config configs/lunar_text2reward.yaml

# Monitor training in TensorBoard
tensorboard --logdir results/
```

Older Text2Reward API runs can resume from an accepted attempt. The loop compares the saved Python with the accepted file and checks the environment, generation mode, few-shot setting and human feedback. Those logs lack a prompt digest, so the exact original prompt cannot be verified.

**Review each API proposal before execution.** The command saves the response and extracted Python, prints the candidate path and SHA-256 digest, and exits with status 2. Read the file first. If you trust it, put only the printed digest in the specified `attempt_N_reward.sha256` file next to the candidate. Rerun the loop with `--resume`, or repeat the original single-policy training command. Each repair requires its own approval. Resuming can spend credits on subsequent attempts and candidates. The application sends a generic validation failure to request repairs.

Approved Python runs with your process permissions. Use an isolated environment for untrusted code. A digest only identifies the reviewed bytes. Local responses and explicit reward files are treated as trusted.

Eureka reads the installed Gymnasium `LunarLander.step` and includes the dynamics, action handling and observation computation up to `state`. The excerpt excludes expert reward calculations. The code checks the reviewed Gymnasium 1.4.0 syntax tree before using the excerpt. Review upstream changes before updating the fingerprint. This prompt requires discrete actions and wind. Each refinement receives the previous winner's source, validation outcomes and component statistics.

To run without an API key, supply reviewed Python responses. Start with an empty response directory. When a file is missing the loop saves `results/<experiment_name>/round_N/prompt.txt` and pauses. Save the response as `<responses-dir>/round_N/candidate_K.py` (indices start at zero) and repeat the same command with `--resume`. Each file gets one validation attempt. A recorded response can only reproduce a proposal, so keep its prompt and training context together.

```bash
python3 scripts/run_t2r_loop.py --config configs/lunar_eureka.yaml --responses-dir results/responses/eureka
```

For a single frozen reward, set `env.reward_file` to an existing Python file, give the run a new name and use `scripts/train.py`. Leave the method’s `overwrite` setting disabled. A conflict with a configured or existing reward file stops training before generation.

When an offline response directory contains a round's `prompt.txt`, the loop stops before using responses if the new prompt differs, including any change in validation feedback.

### Validation and held-out evaluation

`--validation` uses `val_seed` and `val_episodes` in the active search section (50000–50029 in the supplied configurations). Without this flag, `evaluate.py` uses the held-out `eval.seed` and `n_episodes` (99999–100048). Reserve that command for the final comparison after choosing rewards and retraining on fresh training seeds. Each script checks the configuration for overlaps between training, periodic evaluation, validation, test and any configured pilot seeds before starting.

Models go to `models/<experiment_name>/` and reports to `results/<experiment_name>/`. The random baseline uses `results/<config_stem>_random/`. Single-policy validation writes `validation/evaluation.json` and held-out evaluation writes `evaluation.json`. Both reports include the split and per-episode seeds, outcomes and original returns. For a trained agent, `policy` identifies the experiment and the SHA-256 hashes of the evaluation configuration, model and normalization statistics. The loop saves the corresponding validation episodes in each candidate's `val_metrics.json`. Videos replay the first requested episodes, capped at the size of the selected pool.

### LunarLander wind pilot

The first experiment in [the project plan](docs/dokumentacja_wstepna.pdf) compares expert-reward PPO with a uniform random policy. Run it from the repository root after installation. It runs locally on CPU without LLM credentials.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --locked --python 3.11.14 python scripts/run_lunar_pilot.py --config configs/lunar_pilot.yaml
```

The pilot trains a fresh PPO policy for each wind strength and evaluates its final checkpoint and the random policy on the same 20 pilot seeds. A successful landing requires a safe stop with the lander's center between the flags and both legs touching the ground. The report in `results/lunar_wind_pilot_v1/pilot.json` includes the seeds, original environment returns, landing outcomes, and training times. To keep results from multiple runs, give each run its own `experiment_name` in the YAML file. See the [pilot results](docs/pilot_lunar_lander.md).
