"""Validate actual coupled candidate banks, updates, policies and resume state."""
import argparse
import json
from pathlib import Path
import time
import flax.serialization
import jax
import jax.numpy as jnp
import numpy as np
from utils.codex.ukjo1.error_propagation.flow_iql_research import feq_coupled_samples_core_v4 as core
from utils.codex.ukjo1.error_propagation.flow_iql_research import sample_budget_core_v1 as previous


def compare(a, b, exact=False):
    aa, bb = jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)
    assert len(aa) == len(bb)
    largest = 0.
    for x, y in zip(aa, bb):
        x, y = np.asarray(x), np.asarray(y)
        assert x.shape == y.shape
        if exact:
            np.testing.assert_array_equal(x, y)
        else:
            np.testing.assert_allclose(x, y, rtol=2e-5, atol=2e-6)
        if x.size:
            largest = max(largest, float(np.max(np.abs(x.astype(float) - y.astype(float)))))
    return largest


def numpy_expectile(q, tau):
    lo, hi = q.min(0), q.max(0)
    for _ in range(100):
        mid = (lo + hi) / 2
        score = (np.where(q >= mid, tau, 1 - tau) * (q - mid)).mean(0)
        lo, hi = np.where(score > 0, mid, lo), np.where(score > 0, hi, mid)
    return (lo + hi) / 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', choices=('cpu', 'gpu'), default='cpu')
    parser.add_argument('--full-width', action='store_true')
    args = parser.parse_args()
    device = jax.devices(args.device)[0]
    rng = np.random.RandomState(7368)
    batch = dict(observations=jnp.asarray(rng.randn(8, 5), jnp.float32),
        next_observations=jnp.asarray(rng.randn(8, 5), jnp.float32),
        actions=jnp.asarray(np.clip(rng.randn(8, 2), -.9, .9), jnp.float32),
        rewards=jnp.asarray([0, -1, -1, 0, -1, -1, -1, -1], jnp.float32),
        masks=jnp.asarray([0, 1, 1, 0, 1, 1, 1, 1], jnp.float32))
    checked = 0
    for env in core.ENVIRONMENTS:
        for tag in ('995', '999'):
            for n in (1, 3):
                cfg = core.config_for(env, f'g{tag}_n{n}')
                spec = cfg['onestep_specification']
                assert cfg['backup_samples'] == cfg['num_samples'] == spec['actor_label_samples'] == spec['deployment_flow_samples'] == n
                assert cfg['value_hidden_dims'] == cfg['actor_hidden_dims'] == (512,) * 4
                assert cfg['discount'] == (.995 if tag == '995' else .999)
                assert cfg['backup_Q_aggregation'] == ('min' if env.startswith('antmaze-') else 'mean')
                assert spec['mixture_components'] == n and spec['objective'] == 'none'
                checked += 2  # seeds 0 and 1 share this operative config.
    assert checked == 80
    cases = []
    configs = [(env, tag, n) for env in ('antmaze-large-navigate-singletask-v0', 'cube-double-play-singletask-v0')
               for tag in (('995',) if args.full_width and env.startswith('antmaze-') else ('999',) if args.full_width else ('995', '999')) for n in (1, 3)]
    for env, tag, n in configs:
        recipe = f'g{tag}_n{n}'
        cfg = core.config_for(env, recipe, width=512 if args.full_width else 16)
        if args.full_width:
            # Production batch with representative observation/action dimensions.
            obs_dim, action_dim = (61, 8) if env.startswith('antmaze-') else (97, 12)
            data = dict(observations=jnp.asarray(rng.randn(256, obs_dim), jnp.float32),
                next_observations=jnp.asarray(rng.randn(256, obs_dim), jnp.float32),
                actions=jnp.asarray(np.clip(rng.randn(256, action_dim), -.9, .9), jnp.float32),
                rewards=-jnp.ones(256), masks=jnp.ones(256))
        else:
            data = batch
        data = jax.device_put(data, device)
        bounds = core.return_bounds(env, cfg['discount'], -1., 0.)
        state = core.create(0, data['observations'][:1], data['actions'][:1], cfg, recipe)
        state = jax.device_put(state, device)
        spec = cfg['onestep_specification']
        _, _, label, heads, actions, index = core.teacher_batch(state, data, jax.random.PRNGKey(88), spec)
        assert actions.shape[0] == heads.shape[1] == n
        np.testing.assert_array_equal(np.asarray(label), np.asarray(actions)[np.asarray(index), np.arange(len(index))])
        update = jax.jit(core.build_update(recipe, bounds))
        actual, logs = update(state, data)
        jax.block_until_ready(actual)
        assert int(logs['backup/proposal_count']) == int(logs['deployment/teacher_proposal_count']) == n
        assert int(actual.base.q_updates) == int(actual.actor_updates) == 1 and int(actual.base.v_updates) == 0
        values = core.make_probe(recipe, bounds)(actual, data)
        assert bool(values['finite'])
        assert int(values['diagnostic_mixture_components']) == n
        assert core.probe_summary(values, bounds)['mixture_components'] == n
        metadata = core.actor_metadata(cfg, data['observations'].shape[-1], data['actions'].shape[-1])
        assert metadata['components'] == n
        student_parameters = actual.actor(data['observations'], jnp.zeros((len(data['rewards']), metadata['noise_dim'])), return_parameters=True)
        assert student_parameters['logits'].shape == (len(data['rewards']), n)
        assert student_parameters['means'].shape == (len(data['rewards']), n, metadata['action_dim'])
        artifact = core.export_actor(actual, metadata)
        actor_policy = core.make_actor_policy(metadata, backend=args.device)
        single = actor_policy(artifact['actor_params'], data['observations'][0], jax.random.PRNGKey(145))
        assert single.shape == (metadata['action_dim'],) and np.isfinite(np.asarray(single)).all()
        np.testing.assert_array_equal(np.asarray(values['candidate_counts']), [n, n, n])
        # Compare the exact queried bank to an independent NumPy root; separate
        # GPU compilations may round the Q forward pass differently.
        qs = np.asarray(values['diagnostic_proposal_q'], dtype=np.float64)
        if n == 1:
            np.testing.assert_array_equal(np.asarray(values['sampling_root']), qs[0].astype(np.float32))
            one = jnp.asarray([[1., -2., 5.]], jnp.float32)
            for tau in (.1, .5, .9, .99):
                np.testing.assert_array_equal(np.asarray(core.selection_v2.empirical_expectile(one, tau)), np.asarray(one[0]))
        expected = np.asarray(data['rewards']) + cfg['discount'] * np.asarray(data['masks']) * numpy_expectile(qs, .9)
        np.testing.assert_allclose(np.asarray(values['diagnostic_final_target']), np.clip(expected, *bounds), rtol=2e-5, atol=2e-6)
        parameters = core.lean.policy_parameters(actual.base)
        key = jax.random.PRNGKey(791)
        policy = core.make_teacher_policy(actual, backend=args.device)
        selected = policy(parameters, data['observations'][0], key)
        bank, scores = core.deployment_bank(actual, data['observations'][0], key, parameters)
        assert bank.shape[0] == n
        if n == 1:
            np.testing.assert_allclose(np.asarray(selected), np.asarray(bank[0]), rtol=1e-3, atol=1e-3)
            repeated = actor_policy(artifact['actor_params'], data['observations'][0], jax.random.PRNGKey(999))
            np.testing.assert_array_equal(np.asarray(single), np.asarray(repeated))
        if args.full_width:
            np.testing.assert_allclose(np.asarray(selected), np.asarray(bank)[np.asarray(scores).argmax()],
                                       rtol=1e-3, atol=1e-3)
        else:
            np.testing.assert_array_equal(np.asarray(selected), np.asarray(bank)[np.asarray(scores).argmax()])
        if not args.full_width:
            alone, _ = jax.jit(core.base_update(recipe, bounds))(state.base, data)
            compare(actual.base, alone)
            restored = flax.serialization.from_state_dict(state, flax.serialization.to_state_dict(actual))
            continued, _ = update(actual, data)
            resumed, _ = update(restored, data)
            compare(continued, resumed, exact=True)
        cases.append(dict(environment=env, gamma=cfg['discount'], n=n, width=cfg['value_hidden_dims'][0],
                          batch=len(data['rewards']), actual_counts=[n, n, n], MDN_components=n, finite=True))
        print('PASS', env, recipe, 'width', cfg['value_hidden_dims'][0], flush=True)
        if hasattr(jax, 'clear_caches'):
            jax.clear_caches()
    from utils.codex.ukjo1.error_propagation.flow_iql_research.default_gamma_pair_n9_v1 import sha
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(status='pass', time=time.time(), device=str(device),
        full_width=args.full_width, configurations_checked=80, cases=cases,
        core_sha256=sha(core.__file__), scope='Implementation validation; no performance claim'), indent=2) + '\n')


if __name__ == '__main__':
    main()
