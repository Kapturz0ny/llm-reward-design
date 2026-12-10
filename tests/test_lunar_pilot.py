import json
import unittest
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scripts import run_lunar_pilot as pilot


class LunarPilotTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = {
            "experiment_name": "pilot",
            "seed": 42,
            "total_timesteps": 256,
            "eval_freq": 128,
            "n_eval_episodes": 2,
            "env": {"id": "LunarLander-v3", "n_envs": 2, "reward_type": "expert"},
            "ppo": {"policy": "MlpPolicy", "n_steps": 48},
            "pilot": {"seed": 30000, "n_episodes": 4, "wind_powers": [5, 15]},
            "text2reward": {"val_seed": 50000, "val_episodes": 3},
            "eval": {"seed": 99999, "n_episodes": 3},
        }

    def test_refuses_overlapping_seed_pools(self) -> None:
        for seed in [40, 43, 10041, 50002, 99997]:
            with self.subTest(seed=seed):
                self.config["pilot"]["seed"] = seed
                with self.assertRaisesRegex(ValueError, "Overlapping seed pools"):
                    pilot.pilot_seed_pools(self.config)

    def test_rejects_duplicate_or_invalid_winds_before_training(self) -> None:
        for winds in [[15, 15.0], [], [-1], [float("nan")], ["15"]]:
            with self.subTest(winds=winds):
                self.config["pilot"]["wind_powers"] = winds
                with self.assertRaisesRegex(ValueError, "wind_powers"):
                    pilot.run_pilot(self.config)

    def test_expert_and_random_share_pilot_pool_in_each_condition(self) -> None:
        with (
            TemporaryDirectory() as workdir, chdir(workdir),
            patch.object(pilot, "train_ppo_agent") as train,
            patch.object(pilot, "evaluate_saved_model") as score_ppo,
            patch.object(pilot, "build_vec_env") as random_env,
            patch.object(pilot, "evaluate_policy_episodes") as score_random,
        ):
            train.side_effect = [
                (Path("wind5/model.zip"), Path("wind5/vec_normalize.pkl")),
                (Path("wind15/model.zip"), Path("wind15/vec_normalize.pkl")),
            ]
            score_ppo.return_value = {"success_rate": 50.0}
            score_random.return_value = {"success_rate": 0.0}
            path = pilot.run_pilot(self.config)
            self.assertEqual(path, Path("results/pilot/pilot.json"))
            report = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(report["seed_pools"]["pilot"], {"first": 30000, "last": 30003})
            self.assertEqual(report["config"], self.config)
            self.assertEqual(report["checkpoint"], "final")
            self.assertEqual(report["rollout_timesteps"], 96)
            self.assertEqual(report["trained_timesteps_per_condition"], 288)
            self.assertEqual(set(report["versions"]), {
                "python", "gymnasium", "torch", "stable-baselines3", "box2d"
            })
            self.assertEqual([c["wind_power"] for c in report["conditions"]], [5, 15])
            self.assertEqual(train.call_count, 2)
            for i, wind in enumerate([5, 15]):
                args = train.call_args_list[i].kwargs
                self.assertEqual(args["checkpoint"], "final")
                self.assertEqual(args["seed"], 42)
                self.assertEqual(args["env_config"]["kwargs"]["wind_power"], wind)
                self.assertEqual(args["env_config"]["reward_type"], "expert")
                self.assertEqual(args["ppo_config"], self.config["ppo"])
                self.assertEqual(args["total_timesteps"], self.config["total_timesteps"])
                self.assertEqual(score_ppo.call_args_list[i].args[0], args["env_config"])
                self.assertEqual(random_env.call_args_list[i].args[0], args["env_config"])
                for scorer in (score_ppo, score_random):
                    self.assertEqual(scorer.call_args_list[i].kwargs, {
                        "n_episodes": 4, "seed": 30000, "include_episodes": True
                    })
                self.assertEqual(report["conditions"][i]["ppo"], score_ppo.return_value)
                self.assertEqual(report["conditions"][i]["random"], score_random.return_value)
            self.assertNotEqual(train.call_args_list[0].kwargs["models_dir"],
                                train.call_args_list[1].kwargs["models_dir"])
            self.assertEqual(random_env.return_value.close.call_count, 2)
            with self.assertRaises(FileExistsError):
                pilot.run_pilot(self.config)
            self.assertEqual(train.call_count, 2)


if __name__ == "__main__":
    unittest.main()
