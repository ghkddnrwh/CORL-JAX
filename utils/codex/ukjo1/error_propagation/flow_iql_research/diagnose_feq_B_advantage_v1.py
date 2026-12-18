"""Matched-Flow checks and Monte Carlo target diagnostics for FEQ versus B."""
import argparse
import hashlib
import json
from pathlib import Path
import pickle
import time

from utils.codex.ukjo1.error_propagation.flow_iql_research import core as _compat
from utils.codex.ukjo1.error_propagation.flow_iql_research import feq_width512_core_v1 as reference
from utils.codex.ukjo1.error_propagation.flow_iql_research import selection_v2
import flax.serialization
import jax
import jax.numpy as jnp
import numpy as np

from utils.codex.ukjo1.error_propagation.flow_iql_research.log_paths import DIAGNOSIS_ROOT


ROOT = DIAGNOSIS_ROOT / 'feq_B_advantage_g0999_20261203_v1'
PARENT = DIAGNOSIS_ROOT / 'feq_learned_v_target_ablation_g0999_seed01_20261129_v1'


def atomic(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def digest(tree):
    h = hashlib.sha256()
    for x in jax.tree_util.tree_leaves(tree):
        a = np.asarray(x)
        h.update(str((a.shape, a.dtype)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def register(root):
    plan = json.loads((PARENT / 'registration.json').read_text())
    pairs = []
    for code in ('cube2', 'puzzle4'):
        for seed in (0, 1):
            feq = next(j for j in plan['baseline'] if j['code'] == code and j['seed'] == seed)
            b = next(j for j in plan['jobs'] if j['code'] == code and j['seed'] == seed and j['method'] == 'B')
            pairs.append(dict(code=code, seed=seed, environment=feq['environment'],
                FEQ_run=feq['run'], B_run=b['output']))
    record = dict(pairs=pairs, checkpoints=[800000, 900000, 1000000],
        MC_checkpoint=1000000, MC_states=128, MC_actions=4096,
        independent_reference_actions=2048, matched_estimator_queries=36,
        candidate_estimators=['single9', 'average_four_independent9', 'pooled36'],
        predeclared_followup='If single9 target estimation is noisy or biased, test pooled36 versus average4x9 at equal36 action-query budgets; keep actor/deployment9 unchanged.',
        limitations=['MC reference is a large-sample estimate of the learned behavior/critic operator, not true environment Q.',
                    'Frozen checkpoint evidence alone does not establish which training intervention improves success.'],
        created=time.time())
    atomic(root / 'diagnostic_registration.json', record)
    checks = []
    for pair in pairs:
        for step in record['checkpoints']:
            params = []
            for method in ('FEQ', 'B'):
                with (Path(pair[method + '_run']) / f'checkpoint_{step}.pkl').open('rb') as stream:
                    saved = pickle.load(stream)
                params.append(saved['state']['base']['agent']['network']['params'])
            hashes = [digest(x['modules_actor_flow']) for x in params]
            checks.append(dict(code=pair['code'], seed=pair['seed'], step=step,
                BC_Flow_bitwise_equal=hashes[0] == hashes[1], flow_hashes=hashes,
                critic_bitwise_equal=digest(params[0]['modules_critic']) == digest(params[1]['modules_critic'])))
    atomic(root / 'flow_identity_checks.json', dict(checks=checks,
        all_Flow_equal=all(c['BC_Flow_bitwise_equal'] for c in checks)))
    print(json.dumps(dict(pairs=len(pairs), checkpoints_checked=len(checks),
        all_Flow_equal=all(c['BC_Flow_bitwise_equal'] for c in checks))), flush=True)


def load(run, device):
    conf = json.loads((run / 'config.json').read_text())
    ident = conf['identity']
    cfg = dict(ident['config'])
    for key in ('actor_hidden_dims', 'value_hidden_dims'):
        cfg[key] = tuple(cfg[key])
    dims = json.loads((run / 'dataset.json').read_text())
    template = reference.create(ident['seed'], jnp.zeros((1, dims['observation_dim'])),
        jnp.zeros((1, dims['action_dim'])), cfg, ident['recipe'])
    with (run / 'checkpoint_1000000.pkl').open('rb') as stream:
        saved = pickle.load(stream)
    assert saved['identity'] == ident and saved['step'] == 1000000
    return jax.device_put(flax.serialization.from_state_dict(template, saved['state']), device)


def monte_carlo(root, code, seed):
    import ogbench
    plan = json.loads((root / 'diagnostic_registration.json').read_text())
    pair = next(p for p in plan['pairs'] if p['code'] == code and p['seed'] == seed)
    device = jax.devices('gpu')[0]
    feq = load(Path(pair['FEQ_run']), device)
    other = load(Path(pair['B_run']), device)
    assert digest(feq.base.agent.network.params['modules_actor_flow']) == digest(other.base.agent.network.params['modules_actor_flow'])
    env, data, validation = ogbench.make_env_and_datasets(pair['environment'])
    env.close()
    indices = np.random.RandomState(seed + 19401).randint(len(data['actions']), size=128)
    observations = np.asarray(data['next_observations'][indices], np.float32)
    del data, validation
    agents = (feq.base.agent, other.base.agent)

    @jax.jit
    def draw(flow_params, first_q, second_q, obs, key):
        agent = agents[0].replace(network=agents[0].network.replace(params=flow_params))
        ob, noise = reference.lean.bank(agent, obs, key, 64)
        actions = reference.lean.flow(agent, ob, noise, 10)
        return (agent.network.select('target_critic')(ob, actions=actions, params=first_q).mean(0),
                agent.network.select('target_critic')(ob, actions=actions, params=second_q).mean(0))

    arrays = [[], []]
    began = time.monotonic()
    for start in range(0, len(observations), 16):
        obs = jax.device_put(observations[start:start + 16], device)
        banks = [[], []]
        for bank in range(64):
            key = jax.random.PRNGKey(712345 + seed * 10000 + start * 100 + bank)
            first, second = draw(agents[0].network.params, agents[0].network.params,
                                 agents[1].network.params, obs, key)
            banks[0].append(np.asarray(first)); banks[1].append(np.asarray(second))
        for i in range(2):
            arrays[i].append(np.concatenate(banks[i], axis=0))
        print('MC', code, seed, 'states', start + 16, flush=True)
    all_q = [np.concatenate(x, axis=1) for x in arrays]
    summaries = []
    for name, agent, values in zip(('FEQ', 'B'), agents, all_q):
        exact = np.asarray(selection_v2.empirical_expectile(jnp.asarray(values[2048:]), .9))
        reference1024 = np.asarray(selection_v2.empirical_expectile(jnp.asarray(values[2048:3072]), .9))
        q9 = jnp.asarray(values[:2016].reshape(224, 9, 128).transpose(1, 0, 2))
        roots9 = np.asarray(selection_v2.empirical_expectile(q9, .9))
        average4 = roots9.reshape(56, 4, 128).mean(1)
        q36 = jnp.asarray(values[:2016].reshape(56, 36, 128).transpose(1, 0, 2))
        pooled36 = np.asarray(selection_v2.empirical_expectile(q36, .9))
        v = np.asarray(agent.network.select('value')(jnp.asarray(observations)))
        result = dict(method=name, reference_mean=float(exact.mean()),
            reference1024_vs2048_RMS=float(np.sqrt(np.mean((reference1024 - exact)**2))))
        for estimator, roots in [('single9', roots9), ('average4x9', average4), ('pooled36', pooled36)]:
            difference = roots - exact[None, :]
            result[estimator] = dict(bias_mean=float(difference.mean()),
                statewise_bias_RMS=float(np.sqrt(np.mean(difference.mean(0)**2))),
                sampling_std_RMS=float(np.sqrt(np.mean(roots.var(0)))),
                total_RMSE=float(np.sqrt(np.mean(difference**2))))
        if name == 'B':
            result['learnedV_minus_reference_mean'] = float((v - exact).mean())
            result['learnedV_minus_reference_RMS'] = float(np.sqrt(np.mean((v - exact)**2)))
        summaries.append(result)
    atomic(root / 'MC' / f'{code}_s{seed}.json', dict(pair=pair, states=128, actions=4096,
        seconds=time.monotonic() - began, results=summaries))
    np.savez_compressed(root / 'MC' / f'{code}_s{seed}.npz', observations=observations,
                        FEQ_target_Q=all_q[0], B_target_Q=all_q[1])
    print(json.dumps(summaries), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('register', 'mc'))
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--code', choices=('cube2', 'puzzle4'))
    parser.add_argument('--seed', type=int, choices=(0, 1), default=0)
    args = parser.parse_args()
    if args.action == 'register':
        register(args.root)
    else:
        monte_carlo(args.root, args.code, args.seed)
