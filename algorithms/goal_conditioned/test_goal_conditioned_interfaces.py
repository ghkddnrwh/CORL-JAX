"""Check baseline config loading and recovery after interrupted final saving.

    JAX_PLATFORMS=cpu python -m unittest \
        algorithms.goal_conditioned.test_goal_conditioned_interfaces
"""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from algorithms.goal_conditioned.baseline import (
    crl_jax_interface as crl,
    gcbc_jax_interface as gcbc,
    gcivl_jax_interface as gcivl,
    hiql_jax_interface as hiql,
    qrl_jax_interface as qrl,
)
from algorithms.uk_offline.common import checkpointing

import jax
import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[2]


class InterfaceChecks:
    def test_default_hyperparameters_load(self):
        module = self.module
        config = module.TrainConfig()
        self.assertEqual(
            (ROOT / config.hyperparams_path).parent,
            ROOT / "hyperparams/goal_conditioned",
        )
        with patch("sys.argv", ["train"]), contextlib.redirect_stdout(io.StringIO()):
            module.apply_env_hyperparams(config)
        self.assertEqual(config.actor_hidden_dims, (512, 512, 512))
        self.assertEqual(config.lr, 3e-4)

    def test_final_save_interruption_can_resume(self):
        module = self.module

        def environment(*args, **kwargs):
            env = SimpleNamespace(
                unwrapped=SimpleNamespace(task_infos=[{"task_name": "test"}]),
                action_space=module.Box(-1, 1, shape=(2,), dtype=np.float32),
                close=lambda: None,
            )
            data = module.Dataset.create(
                observations=np.arange(24, dtype=np.float32).reshape(8, 3),
                actions=np.zeros((8, 2), np.float32),
                terminals=np.array([0, 0, 0, 1, 0, 0, 0, 1], np.float32),
                valids=np.array([1, 1, 1, 0, 1, 1, 1, 0], np.float32),
            )
            return env, data, None

        metrics = {
            "eval/reward_mean": 0.0,
            "eval/reward_std": 0.0,
            "eval/success_rate": 0.0,
            "eval/success_std": 0.0,
            "eval/d4rl_normalized_score_mean": np.nan,
        }
        real_save = checkpointing.save_pickle_atomic

        def interrupt_final_save(path, state):
            if Path(path).name == "checkpoint.pkl":
                raise OSError("simulated interruption while saving the final model")
            return real_save(path, state)

        with tempfile.TemporaryDirectory() as directory:
            def config():
                value = module.TrainConfig(
                    device="cpu", use_hyperparams=False,
                    hidden_dim=8, actor_n_hiddens=1, batch_size=4,
                    max_timesteps=2, n_episodes=1, eval_at_first_step=False,
                    log_wandb=False, save_best_model=False,
                    checkpoints_path=directory,
                )
                if hasattr(value, "critic_n_hiddens"):
                    value.critic_n_hiddens = 1
                if hasattr(value, "latent_dim"):
                    value.latent_dim = 8
                return value

            run = Path(directory) / config().name / "0"
            with patch.object(module, "make_env_and_datasets", environment), \
                 patch.object(module, "evaluate_tasks", return_value=metrics) as evaluate, \
                 contextlib.redirect_stdout(io.StringIO()):
                with patch.object(checkpointing, "save_pickle_atomic", interrupt_final_save):
                    with self.assertRaisesRegex(OSError, "simulated interruption"):
                        module._train_impl(config())
                interrupted = module.load_pickle(run / "latest_checkpoint.pkl")
                module._train_impl(config())
                # The completed evaluation must survive recovery without being repeated.
                self.assertEqual(evaluate.call_count, 1)

            status = yaml.safe_load((run / "training_status.yaml").read_text())
            self.assertEqual(status["status"], "completed")
            self.assertEqual(status["timestep"], 2)
            self.assertFalse((run / "latest_checkpoint.pkl").exists())
            final = module.load_pickle(run / "checkpoint.pkl")
            self.assertEqual(final["_training_timestep"], 2)
            for key in ("agent", "_numpy_rng_state", "_python_rng_state"):
                expected, expected_tree = jax.tree_util.tree_flatten(
                    interrupted["trainer_state"][key]
                )
                actual, actual_tree = jax.tree_util.tree_flatten(final[key])
                self.assertEqual(actual_tree, expected_tree)
                for a, b in zip(actual, expected):
                    np.testing.assert_array_equal(a, b)


class GCBCTests(InterfaceChecks, unittest.TestCase):
    module = gcbc


class GCIVLTests(InterfaceChecks, unittest.TestCase):
    module = gcivl


class CRLTests(InterfaceChecks, unittest.TestCase):
    module = crl


class HIQLTests(InterfaceChecks, unittest.TestCase):
    module = hiql


class QRLTests(InterfaceChecks, unittest.TestCase):
    module = qrl


if __name__ == "__main__":
    unittest.main()
