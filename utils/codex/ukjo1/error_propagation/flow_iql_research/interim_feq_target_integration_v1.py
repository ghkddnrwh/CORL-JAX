"""Read-only matched 300K evaluation, separate from the final CPU50 results."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import pickle
import statistics
import subprocess
import sys
import time

if __package__:
    from .log_paths import DIAGNOSIS_ROOT
else:
    from log_paths import DIAGNOSIS_ROOT

ROOT = DIAGNOSIS_ROOT / 'feq_target_integration_g0999_seed01_20261203_v1'
MODULE = 'utils.codex.ukjo1.error_propagation.flow_iql_research.interim_feq_target_integration_v1'
STEP = 300000


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def export(root):
    folder = root / 'interim_300k'
    if (folder / 'registration.json').exists():
        return
    plan = json.loads((root / 'registration.json').read_text())
    jobs = []
    checked_sources = {}
    baseline_source_differences = []
    for source in plan['baseline'] + plan['jobs']:
        run = Path(source.get('run', source.get('output')))
        conf_path = run / 'config.json'
        conf = json.loads(conf_path.read_text())
        if 'config_sha256' in source:
            assert sha(conf_path) == source['config_sha256']
        for name, expected in conf['source_sha256'].items():
            if name not in checked_sources:
                path = Path(name)
                if not path.exists():
                    for old in ('flow_iql_research', 'propagation_research'):
                        path = Path(str(path).replace('/utils/' + old + '/',
                            '/utils/codex/ukjo1/error_propagation/' + old + '/'))
                checked_sources[name] = sha(path)
            if checked_sources[name] != expected:
                # Old baseline sources were relocated/refactored. The same
                # current deployment wrapper is applied to all restored models;
                # do not assert that it reproduces every old source byte.
                assert 'output' not in source, name
                baseline_source_differences.append(dict(run=str(run), source=name,
                    expected=expected, current=checked_sources[name]))
        checkpoint = run / f'checkpoint_{STEP}.pkl'
        if not checkpoint.exists():
            checkpoint = run / 'latest.pkl'
        # Read through one open file: a training process may atomically replace
        # latest.pkl, but cannot change the inode opened here.
        with checkpoint.open('rb') as stream:
            raw = stream.read()
        digest = hashlib.sha256(raw).hexdigest()
        saved = pickle.loads(raw)
        assert saved['step'] == STEP
        assert saved['identity'] == conf['identity']
        assert saved['source_sha256'] == conf['source_sha256']
        assert int(saved['state']['base']['q_updates']) == STEP
        assert int(saved['state']['actor_updates']) == STEP
        name = f"{source['method']}_{source['code']}_s{source['seed']}"
        artifact = folder / 'weights' / f'{name}.pkl'
        artifact.parent.mkdir(parents=True, exist_ok=True)
        payload = dict(
            params=saved['state']['base']['agent']['network']['params'],
            actor_params=saved['state']['actor']['params'],
            identity=saved['identity'], step=STEP,
            dimensions=json.loads((run / 'dataset.json').read_text()),
            checkpoint_sha256=digest, config_sha256=sha(conf_path),
            no_optimizer_updates=True,
        )
        with artifact.open('wb') as stream:
            pickle.dump(payload, stream, protocol=pickle.HIGHEST_PROTOCOL)
        jobs.append(dict(id=name, method=source['method'], code=source['code'],
                         seed=source['seed'], environment=source['environment'],
                         run=str(run), artifact=str(artifact),
                         artifact_sha256=sha(artifact), checkpoint_sha256=digest,
                         config_sha256=sha(conf_path)))
    atomic(folder / 'registration.json', dict(
        step=STEP, episodes=10, first_episode_seed=42, jobs=jobs,
        modes=['lean', 'actor'], time=time.time(),
        protocol='auxiliary_matched_300K_cpu10_v1',
        final_evaluation_unchanged='800K/900K/1M each50 episodes',
        source_sha256=sha(__file__), source_files_verified=checked_sources,
        baseline_source_differences=baseline_source_differences,
        deployment_comparison='All models use the same current Lean9/MDN deployment functions and their saved config; older baseline source bytes may differ after relocation.',
        limitations='Only10 paired episodes at300K, not a final performance estimate.'))


def evaluate_job(root, name):
    from utils.codex.ukjo1.error_propagation.flow_iql_research import feq_width512_core_v1 as core
    from utils.codex.ukjo1.error_propagation.flow_iql_research.train_mean_empirical_backup_v1 import evaluate
    from utils.codex.ukjo1.error_propagation.propagation_research.seeded_reset import prepare_seeded_action_space
    import flax.serialization
    import jax
    import jax.numpy as jnp
    import numpy as np
    import ogbench
    from types import SimpleNamespace

    assert all(d.platform == 'cpu' for d in jax.devices())
    folder = root / 'interim_300k'
    plan = json.loads((folder / 'registration.json').read_text())
    assert plan['source_sha256'] == sha(__file__)
    job = next(j for j in plan['jobs'] if j['id'] == name)
    assert sha(job['artifact']) == job['artifact_sha256']
    with Path(job['artifact']).open('rb') as stream:
        saved = pickle.load(stream)
    cfg = dict(saved['identity']['config'])
    for key in ('actor_hidden_dims', 'value_hidden_dims'):
        cfg[key] = tuple(cfg[key])
    dims = saved['dimensions']
    template = core.create(job['seed'], jnp.zeros((1, dims['observation_dim'])),
                           jnp.zeros((1, dims['action_dim'])), cfg,
                           saved['identity']['recipe'])
    params = flax.serialization.from_state_dict(template.base.agent.network.params, saved['params'])
    actor_params = flax.serialization.from_state_dict(template.actor.params, saved['actor_params'])
    assert all(np.isfinite(np.asarray(v)).all() for v in jax.tree_util.tree_leaves((params, actor_params)))
    metadata = core.actor_metadata(cfg, dims['observation_dim'], dims['action_dim'])
    for mode in ('lean', 'actor'):
        output = folder / 'evaluations' / f'{name}_{mode}.json'
        if output.exists():
            continue
        if mode == 'lean':
            policy = core.make_teacher_policy(template)
            payload = dict(base=params, bc_student=None, guided=None,
                           q_updates=jnp.asarray(STEP))
        else:
            policy = core.make_actor_policy(metadata)
            payload = actor_params
        namespace = SimpleNamespace(agent=SimpleNamespace(network=SimpleNamespace(params=payload)))
        env = ogbench.make_env_and_datasets(job['environment'], env_only=True)
        reset_metadata = prepare_seeded_action_space(env, 42)
        result = evaluate(namespace, env, policy, STEP, 10)
        env.close()
        result.update(method=job['method'], code=job['code'], training_seed=job['seed'],
                      environment=job['environment'], policy_mode=mode,
                      checkpoint_sha256=job['checkpoint_sha256'],
                      config_sha256=job['config_sha256'],
                      artifact_sha256=job['artifact_sha256'],
                      no_optimizer_updates=True, reset_metadata=reset_metadata,
                      protocol=plan['protocol'], provisional=True,
                      final_evaluation=False, time=time.time())
        atomic(output, result)
        print(json.dumps(dict(job=name, mode=mode, success=result['success_rate'],
                              seconds=result['seconds'])), flush=True)


def summarize(root):
    import csv
    folder = root / 'interim_300k'
    plan = json.loads((folder / 'registration.json').read_text())
    records = []
    for job in plan['jobs']:
        for mode in ('lean', 'actor'):
            path = folder / 'evaluations' / f"{job['id']}_{mode}.json"
            if not path.exists():
                continue
            result = json.loads(path.read_text())
            assert result['checkpoint_sha256'] == job['checkpoint_sha256']
            assert result['config_sha256'] == job['config_sha256']
            records.append(dict(method=job['method'], code=job['code'], seed=job['seed'],
                                mode=mode, success_pct=100 * result['success_rate']))
    rows = []
    for code in ('cube2', 'puzzle4', 'hmm', 'scene'):
        for mode in ('lean', 'actor'):
            for method in ('FEQ', 'B', 'pooled36', 'avg4x9'):
                values = sorted((r for r in records if r['code'] == code and r['mode'] == mode
                                 and r['method'] == method), key=lambda r: r['seed'])
                if len(values) == 2:
                    percentages = [r['success_pct'] for r in values]
                    rows.append(dict(code=code, mode=mode, method=method,
                                     mean=statistics.mean(percentages),
                                     sample_sd=statistics.stdev(percentages),
                                     seed0=percentages[0], seed1=percentages[1]))
    if records:
        with (folder / 'per_seed_results.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader(); writer.writerows(records)
    if rows:
        with (folder / 'task_mean_sd.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)
    atomic(folder / 'summary.json', dict(evaluations_complete=len(records),
                                         evaluations_expected=64, rows=rows, time=time.time()))
    return len(records)


def run(root):
    folder = root / 'interim_300k'
    plan = json.loads((folder / 'registration.json').read_text())
    pending = [j for j in plan['jobs'] if not all(
        (folder / 'evaluations' / f"{j['id']}_{mode}.json").exists()
        for mode in ('lean', 'actor'))]
    # Put target tasks first; CPU64..95 are separate from all training slots.
    pending.sort(key=lambda j: (('cube2', 'puzzle4', 'hmm', 'scene').index(j['code']), j['seed'], j['method']))
    active = {}
    failures = {}
    (folder / 'stdout').mkdir(exist_ok=True)
    while pending or active:
        for slot, (process, job, stream) in list(active.items()):
            status = process.poll()
            if status is not None:
                stream.close(); del active[slot]
                if status:
                    failures[job['id']] = status
        for slot in range(8):
            if slot in active or not pending:
                continue
            job = pending.pop(0)
            cpus = ','.join(str(c) for c in range(64 + slot * 4, 68 + slot * 4))
            env = dict(os.environ, CUDA_VISIBLE_DEVICES='', JAX_PLATFORMS='cpu',
                       OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                       MUJOCO_GL='egl', XLA_FLAGS='--xla_cpu_multi_thread_eigen=false')
            stream = (folder / 'stdout' / f"{job['id']}.log").open('a')
            process = subprocess.Popen(['taskset', '-c', cpus, sys.executable, '-u', '-m',
                MODULE, 'evaluate', '--root', str(root), '--job', job['id']],
                env=env, stdout=stream, stderr=subprocess.STDOUT)
            active[slot] = process, job, stream
        count = summarize(root)
        atomic(folder / 'status.json', dict(active=[j['id'] for _, j, _ in active.values()],
                    pending=len(pending), failures=failures, completed_evaluations=count, time=time.time()))
        if pending or active:
            time.sleep(5)
    assert not failures, failures


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('export', 'evaluate', 'run', 'summarize'))
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--job')
    args = parser.parse_args()
    root = args.root.resolve()
    if args.action == 'export':
        export(root)
    elif args.action == 'evaluate':
        evaluate_job(root, args.job)
    elif args.action == 'run':
        run(root)
    else:
        print(summarize(root))
