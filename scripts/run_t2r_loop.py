import argparse
import copy
import difflib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from llm_reward.llm import generate_text2reward
from llm_reward.runner import (
    evaluate_saved_model,
    format_validation_report,
    prepare_experiment_dirs,
    record_agent_video,
    train_ppo_agent,
)


def load_config(config_path: Path) -> Dict[str, Any]:
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_code_diff(
    prev_code: str,
    new_code: str,
    diff_path: Path,
    prev_label: str,
    new_label: str,
) -> None:
    """Saves a git-style unified diff comparing two reward functions."""
    diff_lines = difflib.unified_diff(
        prev_code.splitlines(keepends=True),
        new_code.splitlines(keepends=True),
        fromfile=prev_label,
        tofile=new_label,
    )
    diff_path.write_text("".join(diff_lines), encoding="utf-8")


def resolve_candidate_model(cand_mod_dir: Path, checkpoint: str) -> tuple[Path, Path]:
    """Resolves saved model and VecNormalize paths for an already-trained candidate."""
    best_model = cand_mod_dir / "best" / "best_model.zip"
    best_vec = cand_mod_dir / "best" / "vec_normalize.pkl"
    if checkpoint == "best" and best_model.exists() and best_vec.exists():
        return best_model, best_vec
    return cand_mod_dir / "final" / "model.zip", cand_mod_dir / "final" / "vec_normalize.pkl"


def prompt_human_feedback(
    round_idx: int,
    video_path: Optional[Path],
    report_text: str,
) -> Optional[str]:
    """Pauses execution so the user can watch the best candidate's video and provide feedback."""
    print("\n" + "#" * 72)
    print(f"HUMAN-IN-THE-LOOP PAUSE (End of Round {round_idx})")
    print("#" * 72)
    print(report_text)
    print("-" * 72)
    if video_path is not None:
        print(f"Best candidate video saved at:\n  -> {video_path.resolve()}")
        print("Open this .mp4 file, watch the lander, and describe what went wrong.")
    else:
        print("Note: Video recording is disabled or failed.")
    print("-" * 72)
    user_text = input(
        "Enter feedback for the next round (or press Enter to use automatic metrics only):\n> "
    ).strip()
    print("#" * 72 + "\n")
    return user_text if user_text else None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run iterative Text2Reward loop (multi-round, multi-candidate + optional human feedback)."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/lunar_lander.yaml"),
        help="Path to the YAML configuration file.",
    )
    parser.add_argument(
        "--overwrite",
        "--override",
        dest="overwrite",
        action="store_true",
        help="Delete existing models/results directories for this experiment and start fresh.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume an interrupted loop, skipping already-completed rounds and candidates.",
    )
    args = parser.parse_args()

    if args.overwrite and args.resume:
        print("[ERROR] Cannot use --overwrite and --resume together.")
        sys.exit(1)

    config = load_config(args.config)
    exp_name = config["experiment_name"]
    seed = int(config["seed"])

    t2r_cfg = config.get("text2reward", {})
    n_rounds = int(t2r_cfg.get("n_rounds", 3))
    n_candidates = int(t2r_cfg.get("n_candidates", 3))
    few_shot = bool(t2r_cfg.get("few_shot", False))
    max_fix_attempts = int(t2r_cfg.get("max_fix_attempts", 3))
    human_in_the_loop = bool(t2r_cfg.get("human_in_the_loop", False))
    val_episodes = int(t2r_cfg.get("val_episodes", 30))
    val_seed = int(t2r_cfg.get("val_seed", 50000))

    eval_cfg = config.get("eval", {})
    checkpoint = str(eval_cfg.get("checkpoint", "best"))
    record_best_video = bool(eval_cfg.get("record_video", True)) or human_in_the_loop
    video_episodes = int(eval_cfg.get("video_episodes", 3))

    if args.resume:
        root_models_dir = Path("models") / exp_name
        root_results_dir = Path("results") / exp_name
        root_models_dir.mkdir(parents=True, exist_ok=True)
        root_results_dir.mkdir(parents=True, exist_ok=True)
    else:
        try:
            root_models_dir, root_results_dir = prepare_experiment_dirs(
                exp_name, overwrite=args.overwrite
            )
        except FileExistsError as exc:
            print(f"[ERROR] {exc}")
            sys.exit(1)

    with (root_results_dir / "config.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(config, f)

    prev_best_code: Optional[str] = None
    prev_best_report: Optional[str] = None
    prev_human_feedback: Optional[str] = None
    overall_best: Optional[Dict[str, Any]] = None
    evolution_log: List[Dict[str, Any]] = []

    print(
        f"Starting Text2Reward Loop: '{exp_name}' | "
        f"rounds={n_rounds}, candidates/round={n_candidates}, "
        f"human_in_the_loop={human_in_the_loop}, few_shot={few_shot}, resume={args.resume}"
    )

    for round_idx in range(n_rounds):
        print("\n" + "=" * 72)
        print(f"ROUND {round_idx} / {n_rounds - 1}")
        print("=" * 72)

        round_results_dir = root_results_dir / f"round_{round_idx}"
        round_models_dir = root_models_dir / f"round_{round_idx}"
        round_results_dir.mkdir(parents=True, exist_ok=True)

        # Resume support: skip entire round if round_summary.json already exists
        round_summary_path = round_results_dir / "round_summary.json"
        if args.resume and round_summary_path.exists():
            r_sum = json.loads(round_summary_path.read_text(encoding="utf-8"))
            winner_metrics = r_sum["winner_metrics"]
            winner_reward_file = Path(r_sum["winner_reward_file"])
            best_code = winner_reward_file.read_text(encoding="utf-8")

            print(
                f"[Resume] Skipping completed Round {round_idx} "
                f"(Winner: Candidate {r_sum['winner_candidate']}, "
                f"Success={winner_metrics['success_rate']:.1f}%)"
            )

            best_cand_entry = {
                "round": round_idx,
                "candidate": r_sum["winner_candidate"],
                "reward_file": str(winner_reward_file),
                "metrics": winner_metrics,
            }
            if overall_best is None or (
                winner_metrics["success_rate"],
                winner_metrics["mean_reward"],
            ) > (
                overall_best["metrics"]["success_rate"],
                overall_best["metrics"]["mean_reward"],
            ):
                overall_best = best_cand_entry

            evolution_log.append(r_sum)
            prev_best_code = best_code
            prev_best_report = format_validation_report(winner_metrics)
            prev_human_feedback = r_sum.get("human_feedback_for_next_round")
            continue

        candidates_results: List[Dict[str, Any]] = []

        for cand_idx in range(n_candidates):
            print(f"\n--- Round {round_idx} | Candidate {cand_idx + 1}/{n_candidates} ---")
            cand_res_dir = round_results_dir / f"candidate_{cand_idx}"
            cand_mod_dir = round_models_dir / f"candidate_{cand_idx}"
            t2r_dir = cand_res_dir / "text2reward"

            val_metrics_path = cand_res_dir / "val_metrics.json"
            active_reward_file = t2r_dir / "active_reward.py"

            # Resume support: skip candidate if already trained & validated
            if args.resume and val_metrics_path.exists() and active_reward_file.exists():
                val_metrics = json.loads(val_metrics_path.read_text(encoding="utf-8"))
                model_path, vec_norm_path = resolve_candidate_model(cand_mod_dir, checkpoint)
                print(
                    f"[Resume] Skipping completed Candidate {cand_idx} "
                    f"(Success={val_metrics['success_rate']:.1f}%, "
                    f"ExpertReward={val_metrics['mean_reward']:.1f})"
                )
                candidates_results.append(
                    {
                        "round": round_idx,
                        "candidate": cand_idx,
                        "reward_file": str(active_reward_file),
                        "model_path": str(model_path),
                        "vec_norm_path": str(vec_norm_path),
                        "metrics": val_metrics,
                    }
                )
                continue

            # 1. Generate & validate reward code via LLM
            try:
                reward_path = generate_text2reward(
                    env_id=config["env"]["id"],
                    env_kwargs=config["env"].get("kwargs", {}),
                    artifact_dir=t2r_dir,
                    few_shot=few_shot,
                    max_fix_attempts=max_fix_attempts,
                    prev_best_code=prev_best_code,
                    validation_report=prev_best_report,
                    human_feedback=prev_human_feedback,
                    prompt_path=round_results_dir / "prompt.txt",
                )
            except Exception as exc:
                print(f"[WARNING] Candidate {cand_idx} failed generation/validation: {exc}")
                continue

            # 2. Train PPO agent from scratch on shared seed
            cand_env_cfg = copy.deepcopy(config["env"])
            cand_env_cfg["reward_type"] = "text2reward"
            cand_env_cfg["reward_file"] = str(reward_path)

            model_path, vec_norm_path = train_ppo_agent(
                env_config=cand_env_cfg,
                ppo_config=config["ppo"],
                seed=seed,
                total_timesteps=int(config["total_timesteps"]),
                eval_freq=int(config["eval_freq"]),
                n_eval_episodes=int(config["n_eval_episodes"]),
                models_dir=cand_mod_dir,
                results_dir=cand_res_dir,
                checkpoint=checkpoint,
            )

            # 3. Evaluate deterministically on shared validation pool (NOT test pool!)
            print(f"Validating Candidate {cand_idx} ({val_episodes} episodes, val_seed={val_seed})...")
            val_metrics = evaluate_saved_model(
                env_config=cand_env_cfg,
                model_path=model_path,
                vec_norm_path=vec_norm_path,
                n_episodes=val_episodes,
                seed=val_seed,
            )

            with val_metrics_path.open("w", encoding="utf-8") as f:
                json.dump(val_metrics, f, indent=4)

            print(
                f"Candidate {cand_idx} -> Success: {val_metrics['success_rate']:.1f}% | "
                f"Expert Reward: {val_metrics['mean_reward']:.1f} | "
                f"Crash: {val_metrics['crash_rate']:.1f}% | "
                f"Timeout: {val_metrics['timeout_rate']:.1f}% | "
                f"Len: {val_metrics['mean_length']:.1f}"
            )

            candidates_results.append(
                {
                    "round": round_idx,
                    "candidate": cand_idx,
                    "reward_file": str(reward_path),
                    "model_path": str(model_path),
                    "vec_norm_path": str(vec_norm_path),
                    "metrics": val_metrics,
                }
            )

        if not candidates_results:
            raise RuntimeError(
                f"All {n_candidates} candidates failed in Round {round_idx}. Aborting."
            )

        # Select best candidate: primary = success_rate, tie-breaker = original expert mean_reward
        best_cand = max(
            candidates_results,
            key=lambda c: (c["metrics"]["success_rate"], c["metrics"]["mean_reward"]),
        )
        best_code = Path(best_cand["reward_file"]).read_text(encoding="utf-8")
        best_report = format_validation_report(best_cand["metrics"])

        print(
            f"\n>>> ROUND {round_idx} WINNER: Candidate {best_cand['candidate']} "
            f"(Success={best_cand['metrics']['success_rate']:.1f}%, "
            f"ExpertReward={best_cand['metrics']['mean_reward']:.1f})"
        )

        # Save diff vs previous round's winner for easy tracking
        if prev_best_code is not None:
            save_code_diff(
                prev_code=prev_best_code,
                new_code=best_code,
                diff_path=round_results_dir / "diff_vs_prev_best.patch",
                prev_label=f"round_{round_idx - 1}_best.py",
                new_label=f"round_{round_idx}_best.py",
            )

        # Record video ONLY for the round's best candidate
        best_video_path: Optional[Path] = None
        if record_best_video:
            best_env_cfg = copy.deepcopy(config["env"])
            best_env_cfg["reward_type"] = "text2reward"
            best_env_cfg["reward_file"] = best_cand["reward_file"]

            best_video_path = record_agent_video(
                env_config=best_env_cfg,
                vec_norm_path=Path(best_cand["vec_norm_path"]),
                video_dir=round_results_dir / "best_video",
                prefix=f"round_{round_idx}_cand_{best_cand['candidate']}",
                n_episodes=video_episodes,
                seed=val_seed,
                model_path=Path(best_cand["model_path"]),
            )

        # Ask human for feedback if enabled AND there is another round ahead
        human_feedback_for_next: Optional[str] = None
        if human_in_the_loop and (round_idx < n_rounds - 1):
            human_feedback_for_next = prompt_human_feedback(
                round_idx=round_idx,
                video_path=best_video_path,
                report_text=best_report,
            )

        # Track best across all rounds
        if overall_best is None or (
            best_cand["metrics"]["success_rate"],
            best_cand["metrics"]["mean_reward"],
        ) > (
            overall_best["metrics"]["success_rate"],
            overall_best["metrics"]["mean_reward"],
        ):
            overall_best = best_cand
            (root_results_dir / "best_overall_reward.py").write_text(best_code, encoding="utf-8")

        round_summary = {
            "round": round_idx,
            "winner_candidate": best_cand["candidate"],
            "winner_reward_file": best_cand["reward_file"],
            "winner_video": str(best_video_path) if best_video_path else None,
            "winner_metrics": best_cand["metrics"],
            "human_feedback_for_next_round": human_feedback_for_next,
            "all_candidates": [
                {
                    "candidate": c["candidate"],
                    "success_rate": c["metrics"]["success_rate"],
                    "mean_reward": c["metrics"]["mean_reward"],
                    "crash_rate": c["metrics"]["crash_rate"],
                    "timeout_rate": c["metrics"]["timeout_rate"],
                    "reward_file": c["reward_file"],
                }
                for c in candidates_results
            ],
        }
        with round_summary_path.open("w", encoding="utf-8") as f:
            json.dump(round_summary, f, indent=4)

        evolution_log.append(round_summary)
        with (root_results_dir / "evolution_summary.json").open("w", encoding="utf-8") as f:
            json.dump(
                {
                    "experiment_name": exp_name,
                    "n_rounds": n_rounds,
                    "n_candidates": n_candidates,
                    "human_in_the_loop": human_in_the_loop,
                    "overall_best": {
                        "round": overall_best["round"],
                        "candidate": overall_best["candidate"],
                        "success_rate": overall_best["metrics"]["success_rate"],
                        "mean_reward": overall_best["metrics"]["mean_reward"],
                        "reward_file": overall_best["reward_file"],
                    },
                    "rounds": evolution_log,
                },
                f,
                indent=4,
            )

        # Feed this round's best into the next round
        prev_best_code = best_code
        prev_best_report = best_report
        prev_human_feedback = human_feedback_for_next

    print("\n" + "=" * 72)
    print(f"TEXT2REWARD LOOP FINISHED! Full summary: {root_results_dir / 'evolution_summary.json'}")
    if overall_best is not None:
        print(
            f"Best overall: Round {overall_best['round']} / Candidate {overall_best['candidate']} "
            f"(Success={overall_best['metrics']['success_rate']:.1f}%, "
            f"ExpertReward={overall_best['metrics']['mean_reward']:.1f})"
        )
        print(f"Best reward copied to: {root_results_dir / 'best_overall_reward.py'}")
    print("=" * 72)


if __name__ == "__main__":
    main()
