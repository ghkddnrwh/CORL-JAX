"""Register, run and summarize the ten-task C control alongside archived A/B/FEQ."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import time

from . import manage_feq_learned_v_target_g995_v1 as shared
from .default_gamma_pair_n9_v1 import FAMILIES, PREFIX, STEPS, atomic, sha, write_csv

from .log_paths import DIAGNOSIS_ROOT, verify_run_sources


BASE = DIAGNOSIS_ROOT
ROOT = BASE / 'feq_finite_target_v_default10_g995_g999_seed01_20261212_v1'
SEED23_ROOT = BASE / 'feq_finite_target_v_default10_g995_g999_seed23_20261215_v1'
SEED23_FEQ = BASE / 'feq_width512_default10_g995_g999_seed23_20261128_v1'
PREVIOUS = BASE / 'feq_coupled_n6_n12_k_equals_n_default10_g995_g999_seed01_20261207_v2'
ARCHIVE = BASE / 'feq_temporal_controls_g0999_seed01_20261204_v1'
REFERENCES = {
    .995: BASE / 'feq_learned_v_target_ablation_g0995_seed01_20261201_v1',
    .999: BASE / 'feq_learned_v_target_ablation_g0999_seed01_20261129_v1',
}
TRAIN = PREFIX + 'train_feq_finite_target_v_v1'
EVALUATE = PREFIX + 'evaluate_feq_temporal_controls_v1'
SELF = PREFIX + 'manage_feq_finite_target_v_v1'
MODES = ('lean', 'actor')


def read(path):
    return Path(path).read_text()


def record(path):
    return json.loads(read(path))


def eval_path(job, step, mode):
    return Path(job['evaluation_directory']) / f'{step}_{mode}.json'


def score(job, step, mode, config_hash):
    p = eval_path(job, step, mode)
    result = record(p)
    assert (result['environment'], result['training_seed'], result['step'], result['policy_mode']) == (
        job['environment'], job['seed'], step, mode), p
    assert (result['protocol'], result['eval_device'], result['first_episode_seed'], result['n_episodes']) == (
        'last3_cpu50_independent_seeded_episodes_v1', 'cpu', 42, 50), p
    successes = result['episode_successes']
    assert len(successes) == 50 and set(successes) <= {0, 1}, p
    assert abs(statistics.mean(successes) - result['success_rate']) < 1e-7, p
    assert result['config_sha256'] == config_hash, p
    return 100 * statistics.mean(successes)


def audit_archive(job, reference=None):
    out = Path(job['output'])
    cfg_file = out / 'config.json'
    config_hash = sha(cfg_file)
    conf = record(cfg_file)
    ident, done = conf['identity'], record(out / 'completed.json')
    cfg = ident['config']
    assert (ident['environment'], ident['seed'], cfg['discount']) == (
        job['environment'], job['seed'], job['gamma']), out
    assert cfg['value_hidden_dims'] == cfg['actor_hidden_dims'] == [512] * 4
    assert cfg['batch_size'] == 256 and cfg['expectile'] == .9
    assert done['step'] == done['q_updates'] == done['actor_updates'] == 1_000_000
    assert done['v_updates'] == (0 if job['method'] == 'FEQ' else 1_000_000)
    expected, actual = {}, {}
    if reference is not None:
        assert reference['config_sha256'] == config_hash
        expected = {e['path']: e['sha256'] for e in reference['evaluations']}
    if job['method'] == 'C':
        assert ident['recipe'] == 'V_root9' and cfg['backup_samples'] == 9
        verify_run_sources(out, conf['source_sha256'])
    for step in STEPS:
        if job['method'] == 'C':
            checkpoint_hash = sha(out / f'checkpoint_{step}.pkl')
            actor_hash = sha(out / f'actor_{step}.pkl')
        for mode in MODES:
            path = eval_path(job, step, mode)
            score(job, step, mode, config_hash)
            actual[str(path)] = sha(path)
            if job['method'] == 'C':
                result = record(path)
                assert (result['checkpoint_sha256'], result['actor_artifact_sha256']) == (checkpoint_hash, actor_hash)
    if expected:
        assert expected == actual
    return dict(config_sha256=config_hash, evaluation_sha256=actual)


def register(root):
    from .train_feq_finite_target_v_v1 import FiniteTargetControl

    path = root / 'registration.json'
    if path.exists():
        return record(path)
    prior = record(ARCHIVE / 'registration.json')
    existing = {(j['gamma'], j['code'], j['seed']): j for j in prior['jobs'] if j['method'] == 'V_root9'}
    previous = record(PREVIOUS / 'registration.json')
    references, jobs = [], []
    for gamma, source in REFERENCES.items():
        controls = record(source / 'registration.json')
        for job in controls['jobs']:
            references.append({**job, **audit_archive(job)})
        for base in controls['baseline']:
            job = dict(code=base['code'], seed=base['seed'], method='FEQ', gamma=gamma,
                       environment=base['environment'], output=base['run'],
                       evaluation_directory=str(Path(base['evaluations'][0]['path']).parent))
            references.append({**job, **audit_archive(job, base)})
        for code, env in FAMILIES:
            for seed in (0, 1):
                name = f'g{round(1000 * gamma)}_C_{code}_s{seed}'
                job = dict(id=name, code=code, environment=env, gamma=gamma, seed=seed, method='C',
                           recipe='V_root9', output=str(root / 'runs' / name),
                           evaluation_directory=str(root / 'evaluations' / name), origin='new')
                old = existing.get((gamma, code, seed))
                if old:
                    job.update(output=old['output'], evaluation_directory=old['evaluation_directory'],
                               origin='archived', archive_id=old['id'])
                    job.update(audit_archive(job))
                    config = record(Path(job['output']) / 'config.json')['identity']['config']
                    assert config == json.loads(json.dumps(FiniteTargetControl(gamma).config_for(env, 'V_root9')))
                jobs.append(job)
    assert len(jobs) == 40 and len(references) == 120
    assert len({(j['method'], j['environment'], j['gamma'], j['seed']) for j in jobs + references}) == 160
    assert sum(j['origin'] == 'archived' for j in jobs) == len(existing) == 4
    sources = FiniteTargetControl(.995).source_paths()
    digests = {str(p): sha(p) for p in sources}
    manager = Path(__file__).resolve()
    scheduler_hashes = {str(p): sha(p) for p in (manager, Path(shared.__file__).resolve())}
    reg = dict(study='C Finite-target-V vs archived A, B and FEQ', jobs=jobs, references=references,
               discounts=list(REFERENCES), seeds=[0, 1], evaluation_steps=STEPS, episodes=50, first_episode_seed=42,
               steps=1_000_000, width=512, layers=4, expectile=.9, candidate_count=9, batch_size=256,
               objective='MSE to detached current-state target-critic Flow9 empirical expectile',
               continuation='pre-update V(next_state); same reward, mask, head aggregation and clipping as FEQ',
               artifact_root=str(root), source_sha256=digests, scheduler_source_sha256=scheduler_hashes,
               predecessor_root=str(PREVIOUS.resolve()), predecessor_registration_sha256=sha(PREVIOUS / 'registration.json'),
               train_slots=previous['train_slots'], train_cpus=previous['train_cpus'], eval_cpus=previous['eval_cpus'],
               expected_training=40, expected_evaluations=240)
    root.mkdir(parents=True, exist_ok=True)
    atomic(path, reg)
    return reg


def register_seed23(root):
    path = root / 'registration.json'
    if path.exists():
        return record(path)
    parent = record(ROOT / 'registration.json')
    archive = record(SEED23_FEQ / 'registration.json')
    references = []
    for ref in archive['reused_width512'] + archive['jobs']:
        job = {**ref, 'method': 'FEQ'}
        if 'evaluation_directory' not in job:
            job['evaluation_directory'] = str(Path(ref['evaluations'][0]['path']).parent)
        references.append({**job, **audit_archive(job, ref if 'evaluations' in ref else None)})

    jobs = []
    for old in parent['jobs']:
        seed = old['seed'] + 2
        name = f"g{round(1000 * old['gamma'])}_C_{old['code']}_s{seed}"
        job = {k: old[k] for k in ('code', 'environment', 'gamma', 'method', 'recipe')}
        jobs.append(dict(job, id=name, seed=seed, origin='new', output=str(root / 'runs' / name),
                         evaluation_directory=str(root / 'evaluations' / name)))
    expected = {(g, code, seed) for g in parent['discounts'] for code, _ in FAMILIES for seed in (2, 3)}
    for cohort in (jobs, references):
        assert len(cohort) == len(expected)
        assert {(j['gamma'], j['code'], j['seed']) for j in cohort} == expected
    for path_str, digest in parent['source_sha256'].items():
        assert sha(path_str) == digest, path_str
    reg = dict(parent, study='C Finite-target-V seed 2/3 vs archived FEQ', jobs=jobs, references=references,
               seeds=[2, 3], artifact_root=str(root), predecessor_root=str(ROOT.resolve()),
               predecessor_registration_sha256=sha(ROOT / 'registration.json'),
               expected_training=len(jobs), expected_evaluations=len(jobs) * len(STEPS) * len(MODES))
    atomic(path, reg)
    return reg


def analyze(root, plan):
    rows, summary = [], []
    seeds = set(plan['seeds'])
    archived_methods = {job['method'] for job in plan['references']}
    methods = [method for method in ('FEQ', 'A', 'B', 'C') if method in archived_methods or method == 'C']
    for job in plan['references'] + plan['jobs']:
        cfg = Path(job['output']) / 'config.json'
        if not cfg.exists():
            continue
        digest = job.get('config_sha256') or sha(cfg)
        for mode in MODES:
            if not all(eval_path(job, step, mode).is_file() for step in STEPS):
                continue
            values = [score(job, step, mode, digest) for step in STEPS]
            row = {k: job[k] for k in ('method', 'gamma', 'code', 'environment', 'seed')}
            rows.append(dict(**row, deployment=mode, success_800K=values[0], success_900K=values[1],
                             success_1M=values[2], success_pct=statistics.mean(values)))
    for gamma in REFERENCES:
        for code, _ in FAMILIES:
            for mode in MODES:
                cell = dict(gamma=gamma, code=code, deployment=mode)
                for method in methods:
                    pair = {r['seed']: r['success_pct'] for r in rows if r['method'] == method and
                            (r['gamma'], r['code'], r['deployment']) == (gamma, code, mode)}
                    cell[method] = statistics.mean(pair.values()) if pair.keys() == seeds else ''
                    cell[method + '_seed_sd'] = statistics.stdev(pair.values()) if pair.keys() == seeds else ''
                summary.append(cell)
    folder = root / 'analysis'
    folder.mkdir(exist_ok=True)
    for name, data in [('per_seed.csv', rows), ('task_comparison.csv', summary)]:
        tmp = folder / (name + '.tmp')
        write_csv(tmp, data)
        tmp.replace(folder / name)
    return sum(s['C'] != '' for s in summary)


def free_slots(plan, previous, workers, kind):
    train = kind == 'train'
    key = 'training' if train else 'evaluations'
    # The predecessor assigns the lowest free slot first. Its remaining R jobs
    # fit in slots [0, R). Also reserve all slots it still reports occupied.
    remaining = previous['expected_' + key] - previous[key + '_complete']
    occupied = {w['slot'] for w in [*workers.values(), *previous['workers'].values()] if w['kind'] == kind}
    cpus = plan['train_cpus'] if train else plan['eval_cpus']
    return [s for s in range(remaining, len(cpus)) if s not in occupied]


def run(root):
    plan = record(root / 'registration.json')
    for file, digest in {**plan['source_sha256'], **plan['scheduler_source_sha256']}.items():
        assert sha(file) == digest, file
    predecessor = Path(plan['predecessor_root'])
    assert sha(predecessor / 'registration.json') == plan['predecessor_registration_sha256']
    status_path = root / 'controller_status.json'
    reused = sum(job['origin'] == 'archived' for job in plan['jobs'])
    with (root / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        old = record(status_path) if status_path.exists() else {}
        workers, attempts, failures = (old.get(k, {}) for k in ('workers', 'attempts', 'failures'))
        processes = {}
        stopping = False

        def stop(*_):
            nonlocal stopping
            stopping = True

        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)

        def launch(kind, slot, task):
            token, cmd, output, log = task
            cpus = plan[kind + '_cpus'][slot]
            gpu = plan['train_slots'][slot][0] if kind == 'train' else None
            log.parent.mkdir(parents=True, exist_ok=True)
            with log.open('a') as stream:
                child = subprocess.Popen(['taskset', '-c', ','.join(map(str, cpus)), sys.executable, '-u', '-m', *cmd],
                    env=shared.worker_env(gpu), stdin=subprocess.DEVNULL, stdout=stream,
                    stderr=subprocess.STDOUT, start_new_session=True)
            processes[token] = child
            workers[token] = dict(kind=kind, slot=slot, gpu=gpu, pid=child.pid, birth=shared.birth(child.pid),
                                  output=str(output), started=time.time())
            attempts[token] = attempts.get(token, 0) + 1
            with (root / 'events.jsonl').open('a') as events:
                events.write(json.dumps(dict(token=token, attempt=attempts[token], **workers[token])) + '\n')

        last_evals = -1
        while True:
            stopping |= (root / 'STOP').exists()
            previous = record(predecessor / 'controller_status.json')
            for token, w in list(workers.items()):
                child = processes.get(token)
                if child:
                    child.poll()
                if w['birth'] and shared.birth(w['pid']) == w['birth']:
                    if stopping:
                        try:
                            os.kill(w['pid'], signal.SIGTERM)
                        except ProcessLookupError:
                            pass
                    continue
                del workers[token]
                processes.pop(token, None)
                if not Path(w['output']).exists() and not stopping and attempts[token] >= 3:
                    failures[token] = dict(attempts=attempts[token], exit_code=child.returncode if child else None)
            queues = dict(train=[], eval=[])
            trained = evaluated = 0
            for j in plan['jobs']:
                output = Path(j['output'])
                done = output / 'completed.json'
                if done.exists():
                    trained += 1
                elif j['origin'] == 'new':
                    token = 'train:' + j['id']
                    cmd = [TRAIN, '--discount', str(j['gamma']), '--recipe', j['recipe'], '--env', j['environment'],
                           '--seed', str(j['seed']), '--output', str(output)]
                    queues['train'].append((token, cmd, done, output / 'stdout.log'))
                for step in STEPS:
                    for mode in MODES:
                        result = eval_path(j, step, mode)
                        if result.exists():
                            evaluated += 1
                        elif j['origin'] == 'new' and (output / f'actor_{step}.pkl').exists():
                            token = f"eval:{j['id']}:{step}:{mode}"
                            cmd = [EVALUATE, '--run', str(output), '--step', str(step), '--mode', mode, '--output', str(result)]
                            queues['eval'].append((token, cmd, result, result.with_suffix('.log')))
            if not stopping:
                for kind in queues:
                    available = (q for q in queues[kind] if q[0] not in workers and q[0] not in failures)
                    for slot, task in zip(free_slots(plan, previous, workers, kind), available):
                        launch(kind, slot, task)
            complete = (trained == plan['expected_training']
                        and evaluated == plan['expected_evaluations'] and not workers)
            phase = 'complete' if complete else 'stopping' if stopping else 'failed' if failures and not workers else 'running'
            if evaluated != last_evals:
                cells = analyze(root, plan)
                last_evals = evaluated
            if complete:
                assert cells == len(plan['discounts']) * len(FAMILIES) * len(MODES)
            atomic(status_path, dict(phase=phase, pid=os.getpid(), birth=shared.birth(os.getpid()), workers=workers,
                   attempts=attempts, failures=failures, training_complete=trained, expected_training=plan['expected_training'],
                   evaluations_complete=evaluated, expected_evaluations=plan['expected_evaluations'], active_training=sum(w['kind']=='train' for w in workers.values()),
                   active_evaluation=sum(w['kind']=='eval' for w in workers.values()), predecessor_training_complete=previous['training_complete'],
                   predecessor_active_training=previous['active_training'], reused_training=reused, time=time.time()))
            if phase in ('complete', 'failed') or (stopping and not workers):
                return
            time.sleep(5)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('register', 'register-seed23', 'run', 'supervise', 'analyze'))
    parser.add_argument('--root', type=Path)
    args = parser.parse_args()
    root = (args.root or (SEED23_ROOT if args.action == 'register-seed23' else ROOT)).resolve()
    if args.action == 'supervise':
        shared.SELF = SELF
        shared.supervise(root)
    elif args.action == 'run':
        run(root)
    elif args.action == 'register':
        print('Registered cells:', len(register(root)['jobs']))
    elif args.action == 'register-seed23':
        print('Registered cells:', len(register_seed23(root)['jobs']))
    else:
        print('C task/deployment cells with both seeds:', analyze(root, record(root / 'registration.json')))
