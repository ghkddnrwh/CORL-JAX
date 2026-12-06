"""Resumable BC pretraining followed by the existing FEQ Q/MDN runner."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import pickle
import sys
import time
from types import SimpleNamespace

from utils.codex.ukjo1.error_propagation.flow_iql_research import feq_flow_pretrain_core_v1 as core
from utils.codex.ukjo1.error_propagation.flow_iql_research import train_discount_0995_n9_v1 as runner
import flax.serialization
import jax
import numpy as np
import ogbench


def tree_digest(tree):
    digest = hashlib.sha256()
    for value in jax.tree_util.tree_leaves(tree):
        arr = np.asarray(value)
        digest.update(str((arr.shape, arr.dtype)).encode())
        digest.update(arr.tobytes())
    return digest.hexdigest()


def save_pickle(path, payload):
    temporary = path.with_suffix('.tmp')
    with temporary.open('wb') as stream:
        pickle.dump(payload, stream, protocol=pickle.HIGHEST_PROTOCOL)
    temporary.replace(path)


def pretrain(args, cfg, sources):
    out = args.output
    finished = out / 'pretrained_flow.pkl'
    if finished.exists():
        with finished.open('rb') as stream:
            payload = pickle.load(stream)
        assert payload['environment'] == args.env and payload['seed'] == args.seed
        assert payload['updates'] == core.PRETRAIN_STEPS and payload['source_sha256'] == sources
        assert tree_digest(payload['flow_params']) == payload['flow_sha256']
        return payload
    device = jax.devices(args.train_device)[0]
    env, raw, validation = ogbench.make_env_and_datasets(args.env)
    env.close()
    data = {k: np.asarray(raw[k], np.float32) for k in ('observations', 'actions')}
    data['actions'] = np.clip(data['actions'], -1 + 1e-5, 1 - 1e-5)
    del raw, validation
    template = core.create(args.seed, jax.device_put(data['observations'][:1], device),
                           jax.device_put(data['actions'][:1], device), cfg, args.recipe)
    state = core.create_pretrain_state(template)
    initial_q_sha = tree_digest(template.base.agent.network.params['modules_critic'])
    scan = core.make_scan(core.build_pretrain_update(template))
    rng = np.random.RandomState(args.seed)
    latest = out / 'pretrain_latest.pkl'
    step = 0
    if latest.exists():
        with latest.open('rb') as stream:
            saved = pickle.load(stream)
        assert saved['source_sha256'] == sources and saved['seed'] == args.seed
        assert saved['environment'] == args.env
        state = jax.device_put(flax.serialization.from_state_dict(state, saved['state']), device)
        rng.set_state(saved['replay_rng'])
        step = saved['step']
        trace = out / 'pretrain_diagnostics.jsonl'
        if trace.exists():
            records = [json.loads(x) for x in trace.read_text().splitlines()]
            trace.write_text(''.join(json.dumps(x) + '\n' for x in records if x['step'] <= step))
        print('PRETRAIN_RESUME', step, flush=True)
    began = time.monotonic()
    while step < core.PRETRAIN_STEPS:
        n = min(args.chunk, core.PRETRAIN_STEPS - step)
        indices = rng.randint(len(data['actions']), size=(n, cfg['batch_size']))
        batch = {k: jax.device_put(v[indices], device) for k, v in data.items()}
        state, logs = scan(state, batch)
        runner.sync((state, logs))
        step += n
        if step % 1000 == 0 or step == core.PRETRAIN_STEPS:
            value = float(np.asarray(logs['flow_matching_loss']).mean())
            assert np.isfinite(value)
            runner.append(out / 'pretrain_diagnostics.jsonl',
                dict(step=step, flow_matching_loss=value, time=time.time()))
            runner.atomic(out / 'runtime.json', dict(phase='flow_pretraining', step=step,
                pretrain_target=core.PRETRAIN_STEPS, q_updates=0, actor_updates=0,
                time=time.time(), session_wall_seconds=time.monotonic() - began))
            if step % 10000 == 0:
                print('FLOW_PRETRAIN', step, 'FM_LOSS', value, flush=True)
        if step % 100000 == 0 or step == core.PRETRAIN_STEPS:
            save_pickle(latest, dict(state=flax.serialization.to_state_dict(jax.device_get(state)),
                replay_rng=rng.get_state(), step=step, environment=args.env, seed=args.seed,
                source_sha256=sources))
    params = jax.device_get(state.params)
    assert all(np.isfinite(np.asarray(x)).all() for x in jax.tree_util.tree_leaves(params))
    payload = dict(environment=args.env, seed=args.seed, updates=step, flow_params=params,
        flow_sha256=tree_digest(params), source_sha256=sources,
        initial_Q_sha256=initial_q_sha, pretrain_Q_updates=0, pretrain_actor_updates=0)
    save_pickle(finished, payload)
    runner.atomic(out / 'pretrain_completed.json', {k: v for k, v in payload.items() if k != 'flow_params'})
    print('FLOW_PRETRAIN_COMPLETE', step, payload['flow_sha256'], flush=True)
    return payload


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--env', required=True)
    parser.add_argument('--recipe', required=True, choices=core.RECIPES)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--chunk', type=int, default=100)
    parser.add_argument('--train-device', default='gpu')
    args, _ = parser.parse_known_args()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / 'training.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cfg = core.config_for(args.env, args.recipe)
        sources = {str(p): runner.sha(p) for p in core.source_paths()}
        if (args.output / 'completed.json').exists():
            return
        runner.atomic(args.output / 'pretrain_config.json', dict(environment=args.env, seed=args.seed,
            config=cfg, source_sha256=sources, pretrain_steps=core.PRETRAIN_STEPS))
        payload = pretrain(args, cfg, sources)
        device = jax.devices(args.train_device)[0]
        expected_flow = jax.device_put(payload['flow_params'], device)

        def initialize(seed, observations, actions, config, recipe):
            fresh = core.create(seed, observations, actions, config, recipe)
            assert tree_digest(fresh.base.agent.network.params['modules_critic']) == payload['initial_Q_sha256']
            return core.install_pretrained_flow(fresh, expected_flow)

        attributes = {k: getattr(core, k) for k in (
            'ENVIRONMENTS', 'RECIPES', 'config_for', 'source_paths', 'actor_metadata',
            'make_scan', 'build_update', 'probe_summary', 'export_actor')}
        attributes['create'] = initialize
        attributes['make_probe'] = lambda recipe, bounds: core.make_probe(recipe, bounds, expected_flow)
        runner.core = SimpleNamespace(**attributes)
        runner.return_bounds = core.return_bounds
        print('Q_PHASE_START_OR_RESUME', 'Flow fixed; fresh Q/MDN and replay stream', flush=True)
        runner.main()
        completed = args.output / 'completed.json'
        if completed.exists():
            with (args.output / 'latest.pkl').open('rb') as stream:
                final = pickle.load(stream)
            frozen = final['state']['base']['agent']['network']['params']['modules_actor_flow']
            assert tree_digest(frozen) == payload['flow_sha256']
            record = json.loads(completed.read_text())
            record.update(flow_pretrain_updates=core.PRETRAIN_STEPS, flow_updates_during_Q_training=0,
                          frozen_flow_sha256=payload['flow_sha256'], frozen_flow_verified=True)
            runner.atomic(completed, record)


if __name__ == '__main__':
    main()
