"""GC-IQL/DD-GC-IQL regression tests; no OGBench data or GPU required.

Run in an environment with the agents' JAX dependencies installed:
    JAX_PLATFORMS=cpu python -m unittest algorithms.goal_conditioned.test_gciql_jax
"""

import contextlib
import io
import tempfile
import unittest
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from algorithms.goal_conditioned.baseline import gciql_jax_interface as gc
from algorithms.goal_conditioned.delayed_decoupled import ddgciql_jax as dd

import jax
import jax.numpy as jnp
import numpy as np
import yaml


MODULES = (gc, dd)
ROOT = Path(__file__).resolve().parents[2]


def small_config(module, **kwargs):
    config = module.TrainConfig(
        use_hyperparams=False,
        hidden_dim=8,
        actor_n_hiddens=1,
        critic_n_hiddens=1,
        batch_size=4,
        **kwargs,
    )
    return module.apply_env_hyperparams(config)


@lru_cache(maxsize=None)
def make_agent(module, mode="ddpgbc", n=2, discrete=False, const_std=True):
    config = small_config(
        module, actor_loss=mode, num_critics=n, discrete=discrete, const_std=const_std
    )
    if module is dd:
        config.delayed_update_period = 2
    cls = gc.GCIQLAgent if module is gc else dd.DDGCIQLAgent
    actions = np.array([2], np.int32) if discrete else np.zeros((1, 2), np.float32)
    return cls.create(
        7, np.zeros((1, 3), np.float32), actions, module.config_to_agent_config(config)
    )


def batch(discrete=False):
    rng = np.random.RandomState(13)
    data = {
        name: rng.normal(size=(4, 3)).astype(np.float32)
        for name in ("observations", "next_observations", "value_goals", "actor_goals")
    }
    data.update(
        actions=(
            np.array([0, 1, 2, 1], np.int32)
            if discrete else rng.uniform(-0.8, 0.8, (4, 2)).astype(np.float32)
        ),
        rewards=np.array([-1, 0, -1, -1], np.float32),
        masks=np.array([1, 0, 1, 1], np.float32),
    )
    return data


def assert_tree_close(case, actual, expected, **kwargs):
    a, a_tree = jax.tree_util.tree_flatten(actual)
    b, b_tree = jax.tree_util.tree_flatten(expected)
    case.assertEqual(a_tree, b_tree)
    for x, y in zip(a, b):
        np.testing.assert_allclose(x, y, **kwargs)


def tree_norm(tree):
    return sum(float(jnp.sum(jnp.abs(x))) for x in jax.tree_util.tree_leaves(tree))


def compact_dataset(module):
    return module.Dataset.create(
        observations=np.arange(24, dtype=np.float32).reshape(8, 3),
        actions=np.zeros((8, 2), np.float32),
        terminals=np.array([0, 0, 0, 1, 0, 0, 0, 1], np.float32),
        valids=np.array([1, 1, 1, 0, 1, 1, 1, 0], np.float32),
    )


class GCIQLTests(unittest.TestCase):
    def test_default_yaml_and_cli_overrides(self):
        for module in MODULES:
            with self.subTest(algorithm=module.ALGORITHM_NAME):
                config = module.TrainConfig(
                    hidden_dim=16, actor_n_hiddens=2, num_critics=3,
                    actor_learning_rate=0.001, actor_loss="both",
                )
                argv = [
                    "train", "--hidden_dim", "16", "--actor_n_hiddens", "2",
                    "--num_critics", "3", "--actor_learning_rate", "0.001",
                    "--actor_loss", "both",
                ]
                with patch("sys.argv", argv):
                    with contextlib.redirect_stdout(io.StringIO()):
                        module.apply_env_hyperparams(config)
                self.assertEqual(config.actor_hidden_dims, (16, 16))
                self.assertEqual(config.value_hidden_dims, (16, 16, 16))
                self.assertEqual(config.lr, 0.001)
                self.assertEqual(config.num_critics, 3)
                self.assertEqual(config.awr_alpha, 3.0)
                self.assertEqual(config.ddpgbc_alpha, config.alpha)
                if module is dd:
                    self.assertEqual(config.ensemble_size, 3)

    def test_all_shipped_environment_configs_validate(self):
        with open(ROOT / "hyperparams/goal_conditioned/gciql_jax.yml") as stream:
            settings = yaml.safe_load(stream)
        for module in MODULES:
            for env, values in settings.items():
                if env.startswith("_"):
                    continue
                with self.subTest(algorithm=module.ALGORITHM_NAME, env=env):
                    config = module.TrainConfig(env=env)
                    for key, value in values.items():
                        self.assertIn(key, config.__dataclass_fields__)
                        setattr(config, key, value)
                    module._finalize_hyperparams(config)

    def test_goal_relabeling_and_trajectory_boundaries(self):
        idxs = np.tile(np.array([0, 1, 2, 4, 5, 6]), 32)
        for module in MODULES:
            config = module.config_to_agent_config(small_config(module))
            config.update(value_p_curgoal=1.0, value_p_trajgoal=0.0,
                          value_p_randomgoal=0.0)
            dataset = module.GCDataset(compact_dataset(module), config)
            current = dataset.sample(len(idxs), idxs=idxs)
            np.testing.assert_array_equal(current["rewards"], 0)
            np.testing.assert_array_equal(current["masks"], 0)
            np.testing.assert_array_equal(current["observations"], current["value_goals"])
            for geometric in (False, True):
                goals = dataset.sample_goals(idxs, 0, 1, 0, geometric)
                self.assertTrue(np.all(goals > idxs))
                np.testing.assert_array_equal(goals // 4, idxs // 4)
            config.update(value_p_curgoal=0.0, value_p_trajgoal=1.0)
            future = dataset.sample(len(idxs), idxs=idxs)
            np.testing.assert_array_equal(future["rewards"], -1)
            np.testing.assert_array_equal(future["masks"], 1)
            sampled = dataset.dataset.get_random_idxs(1000)
            self.assertFalse(np.isin(sampled, [3, 7]).any())

    def test_frame_stacks_match_and_do_not_cross_episodes(self):
        idxs = np.array([0, 2, 4, 6])
        for module in MODULES:
            config = module.config_to_agent_config(small_config(module, frame_stack=3))
            online = module.GCDataset(compact_dataset(module), config, False)
            cached = module.GCDataset(compact_dataset(module), config, True)
            np.random.seed(11)
            a = online.sample(4, idxs)
            np.random.seed(11)
            b = cached.sample(4, idxs)
            assert_tree_close(self, a, b)
            first = online.get_observations(np.array([4]))
            np.testing.assert_array_equal(first, np.tile(np.array([[12, 13, 14]]), (1, 3)))

    def test_losses_match_gc_iql_and_paired_dd_equations(self):
        data = batch()
        for module in MODULES:
            agent = make_agent(module)
            net = agent.network
            args = (data["observations"], data["value_goals"])
            q_target = np.asarray(net.select("target_critic")(*args, data["actions"]))
            v = np.asarray(net.select("value")(*args))
            next_v = np.asarray(net.select("value")(data["next_observations"], data["value_goals"]))
            q = np.asarray(net.select("critic")(*args, data["actions"]))
            if module is gc:
                residual = q_target.min(axis=0) - v
                advantage = residual
            else:
                residual = q_target - v
                # Change delayed values without changing the regression target.
                from flax.core import freeze, unfreeze
                delayed = unfreeze(agent.delayed_params)
                delayed["modules_value"] = jax.tree_util.tree_map(
                    jnp.zeros_like, delayed["modules_value"]
                )
                agent = agent.replace(delayed_params=freeze(delayed))
                delayed_v = np.asarray(net.select("value")(*args, params=agent.delayed_params))
                delayed_q = np.asarray(net.select("target_critic")(*args, data["actions"], params=agent.delayed_params))
                advantage = (delayed_q - delayed_v)[np.asarray(agent.filter_indices)]
            weights = np.where(advantage >= 0, 0.9, 0.1)
            expected_v = np.mean(weights * residual**2, axis=-1).sum()
            actual_v, _ = agent.value_loss(data, net.params)
            np.testing.assert_allclose(actual_v, expected_v, rtol=1e-5)
            target = data["rewards"] + 0.99 * data["masks"] * next_v
            expected_q = np.mean((q - target)**2, axis=1).sum()
            actual_q, _ = agent.critic_loss(data, net.params)
            np.testing.assert_allclose(actual_q, expected_q, rtol=1e-5)

    def test_actor_and_target_gradients_are_separated(self):
        data = batch()
        for module in MODULES:
            for mode in ("awr", "ddpgbc", "both"):
                with self.subTest(algorithm=module.ALGORITHM_NAME, mode=mode):
                    agent = make_agent(module, mode)
                    grads = jax.grad(lambda p: agent.actor_loss(data, p, agent.rng)[0])(
                        agent.network.params
                    )
                    self.assertGreater(tree_norm(grads["modules_actor"]), 0)
                    for name in ("modules_critic", "modules_target_critic", "modules_value"):
                        self.assertEqual(tree_norm(grads[name]), 0)
                    if mode == "both":
                        self.assertGreater(tree_norm(grads["modules_actor_awr"]), 0)
                    for loss_name, trained in (("critic_loss", "modules_critic"),
                                               ("value_loss", "modules_value")):
                        loss_fn = getattr(agent, loss_name)
                        grads = jax.grad(lambda p: loss_fn(data, p)[0])(agent.network.params)
                        self.assertGreater(tree_norm(grads[trained]), 0)
                        for name, subtree in grads.items():
                            if name != trained:
                                self.assertEqual(tree_norm(subtree), 0)

    def test_all_actor_modes_update_and_sample_finite_actions(self):
        for module in MODULES:
            for mode, discrete, const_std in (
                ("awr", False, True), ("ddpgbc", False, True),
                ("both", False, True), ("awr", True, True),
                ("ddpgbc", False, False),
            ):
                with self.subTest(algorithm=module.ALGORITHM_NAME, mode=mode,
                                  discrete=discrete, const_std=const_std):
                    agent = make_agent(module, mode, discrete=discrete, const_std=const_std)
                    data = batch(discrete)
                    updated, info = agent.update(data)
                    self.assertEqual(int(updated.network.step), 2)
                    self.assertTrue(all(np.isfinite(x) for x in info.values()))
                    for actor_mode in (("awr", "ddpgbc") if mode == "both" else (None,)):
                        actions = np.asarray(updated.sample_actions(
                            data["observations"], data["actor_goals"],
                            seed=jax.random.PRNGKey(3), temperature=0.0,
                            actor_mode=actor_mode,
                        ))
                        self.assertTrue(np.isfinite(actions).all())
                        if discrete:
                            self.assertTrue(np.isin(actions, [0, 1, 2]).all())
                        else:
                            self.assertTrue((np.abs(actions) <= 1).all())

    def test_both_mode_preserves_each_independent_actor_update(self):
        data = batch()
        for module in MODULES:
            both = make_agent(module, "both")
            both_updated, _ = both.update(data)
            single_updated, _ = make_agent(module, "ddpgbc").update(data)
            for name in single_updated.network.params:
                assert_tree_close(self, both_updated.network.params[name],
                                  single_updated.network.params[name], atol=1e-7)
            awr = make_agent(module, "awr")
            # Both-mode AWR has its own default temperature, 3.0.
            awr = awr.replace(config=awr.config.copy({"alpha": 3.0}))
            awr_updated, _ = awr.update(data)
            assert_tree_close(self, both_updated.network.params["modules_actor_awr"],
                              awr_updated.network.params["modules_actor"], atol=1e-7)

    def test_ema_uses_previous_online_critic(self):
        for module in MODULES:
            original = make_agent(module)
            once, _ = original.update(batch())
            twice, _ = once.update(batch())
            expected = jax.tree_util.tree_map(
                lambda q, target: 0.005 * q + 0.995 * target,
                once.network.params["modules_critic"],
                once.network.params["modules_target_critic"],
            )
            assert_tree_close(self, twice.network.params["modules_target_critic"], expected)

    def test_dd_cross_schedule_and_refresh_boundary(self):
        for n in (1, 2, 3, 5):
            for round_index in range(max(n - 1, 1)):
                actual = np.asarray(dd.scheduled_filter_indices(n, round_index))
                np.testing.assert_array_equal(np.sort(actual), np.arange(n))
                if n > 1:
                    self.assertTrue(np.all(actual != np.arange(n)))
                    np.testing.assert_array_equal(actual, (np.arange(n) + 1 + round_index) % n)
            original = make_agent(dd, n=n)
            once, info = original.update(batch())
            self.assertEqual(float(info["value/delayed_update"]), 0)
            assert_tree_close(self, once.delayed_params, original.delayed_params)
            twice, info = once.update(batch())
            self.assertEqual(float(info["value/delayed_update"]), 1)
            for name in twice.delayed_params:
                assert_tree_close(self, twice.delayed_params[name], twice.network.params[name])
            np.testing.assert_array_equal(twice.filter_indices, dd.scheduled_filter_indices(n, 1))
            third, info = twice.update(batch())
            self.assertEqual(float(info["value/delayed_update"]), 0)
            assert_tree_close(self, third.delayed_params, twice.delayed_params)

    def test_checkpoint_roundtrip_preserves_next_update(self):
        for module in MODULES:
            original = make_agent(module, "both", n=3)
            trained, _ = original.update(batch())
            trained, _ = trained.update(batch())
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "checkpoint.pkl"
                config = small_config(module, actor_loss="both", num_critics=3)
                if module is dd:
                    config.delayed_update_period = 2
                module.save_checkpoint(path, trained, config, log_wandb=False)
                restored = module.load_checkpoint(original, path)
            assert_tree_close(self, restored, trained)
            expected, _ = trained.update(batch())
            actual, _ = restored.update(batch())
            assert_tree_close(self, actual, expected)

    def test_checkpoint_rejects_wrong_ensemble_size(self):
        for module in MODULES:
            source = make_agent(module, n=3)
            target = make_agent(module, n=2)
            state = module.serialization.to_state_dict(source)
            restore = gc.restore_agent_state if module is gc else dd.restore_agent
            with self.assertRaises(ValueError):
                restore(target, state)

    def test_final_save_interruption_can_resume(self):
        from algorithms.uk_offline.common import checkpointing

        def environment(*args, **kwargs):
            env = SimpleNamespace(
                unwrapped=SimpleNamespace(task_infos=[{"task_name": "test"}]),
                action_space=gc.Box(-1, 1, shape=(2,), dtype=np.float32),
                close=lambda: None,
            )
            return env, compact_dataset(module), None

        metrics = {
            "eval/reward_mean": 0.0, "eval/reward_std": 0.0,
            "eval/success_rate": 0.0, "eval/success_std": 0.0,
            "eval/d4rl_normalized_score_mean": np.nan,
        }
        real_save = checkpointing.save_pickle_atomic

        def interrupt_final_save(path, state):
            if Path(path).name == "checkpoint.pkl":
                raise OSError("simulated interruption while saving the final model")
            return real_save(path, state)

        for module in MODULES:
            with self.subTest(algorithm=module.ALGORITHM_NAME):
                with tempfile.TemporaryDirectory() as directory:
                    def config():
                        return small_config(
                            module, device="cpu", max_timesteps=2,
                            log_wandb=False, checkpoints_path=directory,
                            eval_at_first_step=False, n_episodes=1,
                            save_best_model=False,
                        )

                    with patch.object(module, "make_env_and_datasets", environment), \
                         patch.object(module, "evaluate_tasks", return_value=metrics), \
                         contextlib.redirect_stdout(io.StringIO()):
                        with patch.object(checkpointing, "save_pickle_atomic", interrupt_final_save):
                            with self.assertRaisesRegex(OSError, "simulated interruption"):
                                module._train_impl(config())
                        module._train_impl(config())
                    run = Path(directory) / config().name / "0"
                    status = yaml.safe_load((run / "training_status.yaml").read_text())
                    self.assertEqual(status["status"], "completed")
                    state = module.load_pickle(run / "checkpoint.pkl")
                    self.assertEqual(state["_training_timestep"], 2)
                    self.assertIn("_numpy_rng_state", state)
                    self.assertIn("_python_rng_state", state)


if __name__ == "__main__":
    unittest.main()
