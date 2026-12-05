# LLM Reward Design

Automated reward function design for Reinforcement Learning using Large Language Models (PPO, Stable-Baselines3, Gymnasium).

## 1. Installation

Make sure you have [uv](https://docs.astral.sh/uv/) installed. Then sync the environment:

```bash
uv sync
```

*(Note: On Linux, if `box2d` requires compilation, install `swig` and `build-essential` via `apt`).*

## 2. Configuration

Edit `configs/lunar_lander.yaml` to customize the experiment before running:

- **Experiment output folder:** Change `experiment_name` (e.g., `"lunar_lander_expert"` or `"lunar_lander_sparse"`).
- **Reward mode:** Under `env.reward_type`, set `"expert"` (dense original reward) or `"sparse"` (0/1 goal reward).
- **Video recording:** Under `eval`, set `record_video: true` (or `false`) and adjust `video_episodes: 3` to choose how many evaluation episodes are saved to `.mp4`.

## 3. Usage

```bash
# Activate virutal environment
source .venv/bin/activate

# Train the agent:
python3 scripts/train.py --config configs/lunar_lander.yaml

# Evaluate the trained agent (and record videos):
python3 scripts/evaluate.py --config configs/lunar_lander.yaml

# Monitor training in TensorBoard:
tensorboard --logdir results/
```

Trained checkpoints are saved to `models/<experiment_name>/`, while metrics, logs, and `.mp4` videos are saved to `results/<experiment_name>/`.
