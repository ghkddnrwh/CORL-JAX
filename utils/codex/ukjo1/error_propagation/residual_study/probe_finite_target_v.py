"""Measure fitting error against E[root9|s] on the two archived common-graph controls."""
import argparse
import json
import pickle
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from .common import DATA, split
from ..flow_iql_research import feq_temporal_controls_core_v1 as core
from ..flow_iql_research.default_gamma_pair_n9_v1 import atomic, sha
from ..flow_iql_research.manage_feq_finite_target_v_v1 import ARCHIVE
from ..flow_iql_research.selection_v2 import empirical_expectile


def probe(task, seed):
    registered = json.loads((ARCHIVE / 'registration.json').read_text())
    jobs = [j for j in registered['jobs'] if j['code'] == task and j['seed'] == seed and j['method'] in ('B', 'V_root9')]
    assert len(jobs) == 2
    checkpoints, params, metadata = {}, {}, {}
    for job in jobs:
        name = 'C' if job['method'] == 'V_root9' else 'B'
        directory = Path(job['output'])
        path = directory / 'checkpoint_1000000.pkl'
        checkpoints[name] = sha(path)
        metadata[name] = json.loads((directory / 'dataset.json').read_text())
        with path.open('rb') as stream:
            payload = pickle.load(stream)
        cfg = core.config_for(job['environment'], job['recipe'])
        assert json.loads(json.dumps(cfg)) == payload['identity']['config'] and payload['step'] == 1_000_000
        params[name] = jax.device_put({k: v for k, v in payload['state']['base']['agent']['network']['params'].items()
                                      if k in ('modules_actor_flow', 'modules_target_critic', 'modules_value')})
        del payload
    assert metadata['B'] == metadata['C']
    assert all(np.array_equal(x, y) for x, y in zip(jax.tree_util.tree_leaves(params['B']['modules_actor_flow']),
                                                   jax.tree_util.tree_leaves(params['C']['modules_actor_flow'])))
    dims = metadata['C']
    agent = core.create(seed, jnp.zeros((1, dims['observation_dim'])), jnp.zeros((1, dims['action_dim'])),
                        cfg, 'V_root9').base.agent
    bounds = (dims['return_lower'], dims['return_upper'])
    data = split(task, 'validation')
    with np.load(DATA / task / 'indices.npz') as f:
        indices = f['next_indices'][:64].copy()
    assert len(np.unique(indices)) == 64 and np.all(data['masks'][indices] == 1)
    obs = data['next_observations'][indices]
    rewards = data['rewards'][indices]

    @jax.jit
    def roots(flow_params, p_b, p_c, states, key):
        local = agent.replace(network=agent.network.replace(params={'modules_actor_flow': flow_params}))
        expanded, noise = core.lean.bank(local, states, key, 16*9)
        acts = core.lean.flow(local, expanded, noise, 10)

        def values(target):
            q = agent.network.select('target_critic')(expanded, actions=acts, params={'modules_target_critic': target})
            q = core.feq.aggregate(q, cfg).reshape(16, 9, -1)
            return jax.vmap(empirical_expectile, in_axes=(0, None))(q, .9)

        return jnp.stack((values(p_b), values(p_c)))

    buffer = np.empty((2, 64, 64), np.float64)
    key = jax.random.PRNGKey(771924 + 10*seed + (task == 'puzzle4'))
    for start in range(0, len(obs), 8):
        for rep in range(0, 64, 16):
            k = jax.random.fold_in(jax.random.fold_in(key, start), rep)
            buffer[:, rep:rep+16, start:start+8] = np.asarray(roots(
                params['C']['modules_actor_flow'], params['B']['modules_target_critic'],
                params['C']['modules_target_critic'], obs[start:start+8], k))

    results = {}
    for name, labels in zip(('B', 'C'), buffer):
        value = np.asarray(agent.network.select('value')(obs, params={'modules_value': params[name]['modules_value']}))
        first, second = (part.mean(axis=0) for part in np.split(labels, 2))
        mse = float(np.mean((value-first)*(value-second)))
        clipped = np.clip(rewards + .999*labels, *bounds)
        aggregate_then_clip = np.clip(rewards + .999*labels.mean(0), *bounds)
        results[name] = dict(finite_mean_fit_mse_cross=mse, finite_mean_fit_rms=np.sqrt(max(0., mse)),
                             root9_bank_sd_rms=np.sqrt(np.mean(labels.var(0, ddof=1))),
                             mean_prediction_bias=float(np.mean(value-labels.mean(0))),
                             clip_order_gap_rms=np.sqrt(np.mean((clipped.mean(0)-aggregate_then_clip)**2)),
                             individual_bank_clip_fraction=float(np.mean(clipped != rewards+.999*labels)),
                             checkpoint_sha256=checkpoints[name])
    return dict(task=task, gamma=.999, seed=seed, step=1_000_000, split='OGBench validation nonterminal next states',
                indices=indices.tolist(), banks_per_state=64, actions_per_bank=9, matched_flow=True,
                results=results, source_sha256=sha(__file__))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', choices=('cube2', 'puzzle4'))
    parser.add_argument('seed', type=int, choices=(0, 1))
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    atomic(args.output, probe(args.task, args.seed))
