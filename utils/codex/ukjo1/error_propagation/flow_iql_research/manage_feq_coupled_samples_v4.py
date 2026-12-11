"""Unified coupled-N queue: N1/3/6/12 seeds0/1; seed2/3 additions held.

Frozen v2 learners continue existing N6/12 runs. New N1/3 runs use v4.
One controller owns all GPU and evaluation slots; older pending runs go first.
"""
import argparse
from collections import defaultdict
import copy
import csv
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import statistics
import subprocess
import sys
import time
from utils.codex.ukjo1.error_propagation.flow_iql_research import manage_feq_coupled_samples_v2 as frozen
from utils.codex.ukjo1.error_propagation.flow_iql_research.default_gamma_pair_n9_v1 import FAMILIES, PREFIX, STEPS, atomic, sha, write_csv
ROOT = frozen.ROOT
EXTENSION = ROOT.parent / 'feq_coupled_n1_n3_k_equals_n_default10_g995_g999_seed01_20261210_v1'
SELF = PREFIX + 'manage_feq_coupled_samples_v4'
TRAIN = PREFIX + 'train_feq_coupled_samples_v2'
EVAL = PREFIX + 'evaluate_feq_coupled_samples_v2'
shared = frozen.shared
birth = frozen.birth
worker_env = frozen.worker_env


def stage(root, extension):
    from utils.codex.ukjo1.error_propagation.flow_iql_research import feq_coupled_samples_core_v4 as core
    original = json.loads((root / 'registration.json').read_text())
    assert len(original['jobs']) == 80 and all(j['seed'] in (0, 1) for j in original['jobs'])
    assert len(original.get('held_jobs', [])) == 40
    assert json.loads((Path(original['held_extension']) / 'registration.json').read_text())['phase'] == 'on_hold'
    assert not (root / 'STOP').exists()
    for path, digest in {**original['source_sha256'], **original['scheduler_source_sha256']}.items():
        assert sha(path) == digest, path
    for name in ('functional.json', 'full_width_gpu.json'):
        check = json.loads((extension / 'validation' / name).read_text())
        assert check['status'] == 'pass' and check['core_sha256'] == sha(core.__file__)
    artifacts = Path('/data/sda2/ukjo1/codex/error_propagation') / extension.relative_to(Path.cwd())
    artifacts.mkdir(parents=True, exist_ok=True)
    assert shutil.disk_usage(artifacts).free > 80 * 1024**3
    jobs = []
    for code, environment in FAMILIES:
        for gamma, tag in ((.995, '995'), (.999, '999')):
            for n in (1, 3):
                for seed in (0, 1):
                    name = f'g{tag}_n{n}_{code}_s{seed}'
                    cfg = core.config_for(environment, f'g{tag}_n{n}')
                    spec = cfg['onestep_specification']
                    assert cfg['discount'] == gamma
                    assert cfg['backup_samples'] == cfg['num_samples'] == spec['actor_label_samples'] == spec['deployment_flow_samples'] == spec['mixture_components'] == n
                    assert cfg['actor_hidden_dims'] == cfg['value_hidden_dims'] == (512,) * 4
                    assert cfg['batch_size'] == 256 and cfg['expectile'] == .9 and cfg['tau'] == .005
                    assert cfg['backup_Q_aggregation'] == ('min' if environment.startswith('antmaze-') else 'mean')
                    output = artifacts / 'runs' / name
                    assert not (output / 'config.json').exists(), output
                    jobs.append(dict(id=name, method=f'coupled_n{n}', recipe=f'g{tag}_n{n}', code=code,
                        environment=environment, gamma=gamma, n=n, seed=seed, bootstrap_samples=n,
                        actor_label_samples=n, deployment_flow_samples=n, MDN_components=n,
                        output=str(output), evaluation_directory=str(extension / 'evaluations' / name),
                        train_module=PREFIX + 'train_feq_coupled_samples_v4',
                        evaluation_module=PREFIX + 'evaluate_feq_coupled_samples_v4', queue_priority=1))
    assert len(jobs) == 80
    assert not ({j['id'] for j in jobs} & {j['id'] for j in original['jobs']})
    plan = copy.deepcopy(original)
    plan['jobs'].extend(jobs)
    plan.update(sample_counts=[1, 3, 6, 12], report_sample_counts=[1, 3, 6, 9, 12],
        methods=[f'coupled_n{n}' for n in (1, 3, 6, 12)], seeds=[0, 1],
        seeds_by_gamma={'0.995': [0, 1], '0.999': [0, 1]}, expected_training=160,
        expected_evaluations=960, updated=time.time(), small_N_extension=str(extension),
        extension_registration=str(extension / 'registration.json'), active_extensions=[str(extension)] )
    plan['source_sha256'].update({str(path): sha(path) for path in core.source_paths()})
    plan['scheduler_source_sha256'].update({str(Path(__file__).resolve()): sha(__file__)})
    plan['notes'].append('2026-12-10: hold all40 seed2/3 additions. Add N=K1/3, gamma.995/.999, seeds0/1 (80 jobs). Existing pending jobs retain priority.')
    expected = {(env, gamma, n, seed) for _, env in FAMILIES for gamma in (.995, .999) for n in (1, 3, 6, 12) for seed in (0, 1)}
    assert len(plan['jobs']) == len(expected) == 160
    assert {(j['environment'], j['gamma'], j['n'], j['seed']) for j in plan['jobs']} == expected
    assert len({j['output'] for j in plan['jobs']}) == 160
    assert len(plan['reference_n9']) == 40 and not any(j['seed'] in (2, 3) for j in plan['jobs'])
    atomic(extension / 'proposed_parent_registration.json', plan)
    atomic(extension / 'registration.json', dict(study='FEQ coupled N=K1/3 default10', created=time.time(),
        parent_root=str(root), parent_registration_sha256=sha(root / 'registration.json'),
        gamma=[.995, .999], seeds=[0, 1], sample_counts=[1, 3], MDN_components='equals_N',
        jobs=jobs, expected_training=80, expected_evaluations=480,
        source_sha256={str(path): sha(path) for path in core.source_paths()},
        scheduler_source_sha256=plan['scheduler_source_sha256'], artifact_root=str(artifacts),
        scheduler='Parent v4 controller owns all slots; do not start a second controller here.',
        N1_semantics='One-sample expectile equals its Q; Lean has no candidate competition; K1 location-only actor deployment is deterministic.',
        held_seed23_extension=original['held_extension'], phase='staged'))
    (extension / 'source').mkdir(exist_ok=True)
    for source in [__file__, *map(str, core.source_paths())]:
        name = Path(source).name
        shutil.copyfile(source, extension / 'source' / ('vendor_' + name if Path(source).parent.name == 'vendor' else name))
    atomic(extension / 'validation' / 'registration.json', dict(status='pass', time=time.time(), new_jobs=80,
        held_seed23_jobs=40, duplicate_ids=0, existing_training_sources_unchanged=True,
        all_four_counts_equal_N=True, existing_pending_priority=0, added_priority=1))
    print(json.dumps(dict(staged_jobs=80, active_total=160, held_jobs=40)))


def analyze(root):
    plan = json.loads((root / 'registration.json').read_text())
    rows, groups = [], defaultdict(dict)
    for job in plan['jobs']:
        output = Path(job['output'])
        digest = sha(output / 'config.json') if (output / 'config.json').exists() else None
        for mode in ('lean', 'actor'):
            values = []
            for step in STEPS:
                path = Path(job['evaluation_directory']) / f'{step}_{mode}.json'
                if not path.exists():
                    continue
                r = json.loads(path.read_text())
                assert r['environment'] == job['environment'] and r['training_seed'] == job['seed']
                assert r['step'] == step and r['policy_mode'] == mode and r['n_episodes'] == 50
                assert r['bootstrap_samples'] == r['actor_label_samples'] == r['lean_deployment_samples'] == r['MDN_components'] == job['n']
                assert r['config_sha256'] == digest
                values.append(100 * r['success_rate'])
            mean = statistics.mean(values) if len(values) == 3 else ''
            rows.append(dict(code=job['code'], gamma=job['gamma'], n=job['n'], k=job['n'], seed=job['seed'],
                deployment=mode, origin='new', points=len(values), mean_success_pct=mean, run_directory=job['output']))
            if len(values) == 3:
                groups[(job['code'], job['gamma'], job['n'], mode)][job['seed']] = mean
    for ref in plan['reference_n9']:
        assert sha(Path(ref['output']) / 'config.json') == ref['config_sha256']
        for mode in ('lean', 'actor'):
            values = []
            for record in ref['evaluations']:
                if record['mode'] != mode:
                    continue
                assert sha(record['path']) == record['sha256']
                values.append(100 * json.loads(Path(record['path']).read_text())['success_rate'])
            assert len(values) == 3
            mean = statistics.mean(values)
            rows.append(dict(code=ref['code'], gamma=ref['gamma'], n=9, k=9, seed=ref['seed'],
                deployment=mode, origin='reference_only', points=3, mean_success_pct=mean, run_directory=ref['output']))
            groups[(ref['code'], ref['gamma'], 9, mode)][ref['seed']] = mean
    summary = []
    for (code, gamma, n, mode), values in groups.items():
        required = plan['seeds_by_gamma'][str(gamma)]
        seeds = sorted(values)
        assert set(seeds) <= set(required)
        summary.append(dict(code=code, gamma=gamma, n=n, k=n, deployment=mode,
            mean=statistics.mean(values.values()), sample_sd=statistics.stdev(values.values()) if len(values) > 1 else '',
            num_seeds=len(seeds), expected_seeds=len(required), seeds=','.join(map(str, seeds)),
            complete=seeds == required, **{f'seed{s}': values.get(s, '') for s in range(4)}))
    summary.sort(key=lambda r: (r['gamma'], r['code'], r['n'], r['deployment']))
    macros = []
    for gamma in plan['gamma']:
        required = plan['seeds_by_gamma'][str(gamma)]
        # All N and deployments must have all ten tasks for a seed to enter a macro comparison.
        paired = [seed for seed in required if all(seed in groups[(code, gamma, n, mode)]
                  for code, _ in FAMILIES for n in plan['report_sample_counts'] for mode in ('lean', 'actor'))]
        if not paired:
            continue
        for n in plan['report_sample_counts']:
            for mode in ('lean', 'actor'):
                values = {seed: statistics.mean(groups[(code, gamma, n, mode)][seed] for code, _ in FAMILIES) for seed in paired}
                macros.append(dict(gamma=gamma, n=n, deployment=mode, mean=statistics.mean(values.values()),
                    sample_sd=statistics.stdev(values.values()) if len(values) > 1 else '',
                    num_environments=10, num_seeds=len(paired), expected_seeds=len(required),
                    seeds=','.join(map(str, paired)), complete=paired == required,
                    **{f'seed{s}': values.get(s, '') for s in range(4)}))
    folder = root / 'analysis'
    folder.mkdir(exist_ok=True)
    write_csv(folder / 'per_seed_results.csv', rows)
    write_csv(folder / 'task_mean_sd.csv', summary)
    if macros:
        write_csv(folder / 'environment_macro_mean_sd.csv', macros)
    else:
        with (folder / 'environment_macro_mean_sd.csv').open('w', newline='') as stream:
            csv.writer(stream).writerow(['gamma', 'n', 'deployment', 'mean', 'sample_sd', 'num_environments', 'num_seeds', 'expected_seeds', 'seeds', 'complete', 'seed0', 'seed1'])
    evals = sum(r['points'] for r in rows if r['origin'] == 'new')
    expected = 6 * len(plan['jobs'])
    complete = evals == expected and all((Path(j['output']) / 'completed.json').exists() for j in plan['jobs']) and all(r['complete'] for r in summary)
    atomic(folder / 'summary.json', dict(complete=complete, new_evaluations=evals, expected_new_evaluations=expected,
        complete_cells=sum(r['complete'] for r in summary), available_cells=len(summary), expected_cells=len(FAMILIES) * len(plan['gamma']) * len(plan['report_sample_counts']) * 2,
        reference_n9_runs=len(plan['reference_n9']), seeds_by_gamma=plan['seeds_by_gamma'], time=time.time()))
    if complete:
        lines = ['FEQ N=K1/3/6/9/12: gamma.995/.999 seeds0/1; 512x4.',
                 'Each seed: 800K/900K/1M success mean. Mean +/- sample SD across training seeds.',
                 'Existing N9 reused; no reference retraining.']
        lines += [f"{r['code']} | {r['gamma']} | N{r['n']} | {r['deployment']} | {r['mean']:.2f} +/- {r['sample_sd']:.2f} | seeds={r['seeds']}" for r in summary]
        (folder / 'RESULTS_KO.txt').write_text('\n'.join(lines) + '\n')
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        for gamma in plan['gamma']:
            for mode in ('lean', 'actor'):
                fig, axes = plt.subplots(2, 5, figsize=(15, 6), sharey=True)
                for ax, (code, _) in zip(axes.flat, FAMILIES):
                    selected = [next(r for r in summary if r['code'] == code and r['gamma'] == gamma and r['deployment'] == mode and r['n'] == n) for n in plan['report_sample_counts']]
                    ax.errorbar(plan['report_sample_counts'], [r['mean'] for r in selected], yerr=[r['sample_sd'] for r in selected], marker='o', capsize=3)
                    for i, seed in enumerate(plan['seeds_by_gamma'][str(gamma)]):
                        shift = .08 * (i - (len(plan['seeds_by_gamma'][str(gamma)]) - 1) / 2)
                        ax.scatter([n + shift for n in plan['report_sample_counts']], [r[f'seed{seed}'] for r in selected], s=12, c='black')
                    ax.set_title(code)
                    ax.set_xticks(plan['report_sample_counts'])
                    ax.set_ylim(0, 105)
                    ax.grid(alpha=.2)
                fig.suptitle(f'Coupled N=K, gamma={gamma}, {mode}, seeds={plan["seeds_by_gamma"][str(gamma)]}')
                fig.tight_layout()
                fig.savefig(folder / f'success_g{gamma}_{mode}.png', dpi=180)
                plt.close(fig)
    return complete



def run(root):
    plan = json.loads((root / 'registration.json').read_text())
    for path, digest in {**plan['source_sha256'], **plan['scheduler_source_sha256']}.items():
        assert sha(path) == digest, path
    with (root / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        statuspath = root / 'controller_status.json'
        previous = json.loads(statuspath.read_text()) if statuspath.exists() else {}
        workers, attempts, failures = (previous.get(k, {}) for k in ('workers', 'attempts', 'failures'))
        children, stopping = {}, [False]
        last_analysis = 0.
        signal.signal(signal.SIGTERM, lambda *_: stopping.__setitem__(0, True))
        signal.signal(signal.SIGINT, lambda *_: stopping.__setitem__(0, True))

        def event(kind, **fields):
            with (root / 'events.jsonl').open('a') as stream:
                stream.write(json.dumps(dict(kind=kind, time=time.time(), **fields)) + '\n')

        def spawn(token, command, cpus, gpu, output, log, kind, slot):
            log.parent.mkdir(parents=True, exist_ok=True)
            with log.open('a') as stream:
                child = subprocess.Popen(['taskset', '-c', ','.join(map(str, cpus)), sys.executable, '-u', *command],
                    env=worker_env(gpu), stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
            children[token] = child
            attempts[token] = attempts.get(token, 0) + 1
            workers[token] = dict(pid=child.pid, birth=birth(child.pid), kind=kind, slot=slot,
                                  gpu=gpu, output=str(output), started=time.time())
            event('START', token=token, pid=child.pid, gpu=gpu, slot=slot, attempt=attempts[token])

        while True:
            stopping[0] |= (root / 'STOP').exists()
            external = []
            for directory in plan['other_controllers']:
                path = Path(directory) / 'controller_status.json'
                other = json.loads(path.read_text()) if path.exists() else {}
                external.extend(w for w in other.get('workers', {}).values()
                    if w.get('birth') is not None and birth(w['pid']) == w['birth'])
            for token, worker in list(workers.items()):
                child = children.get(token)
                code = child.poll() if child is not None else None
                if worker.get('birth') is not None and birth(worker['pid']) == worker['birth']:
                    if stopping[0]:
                        os.kill(worker['pid'], signal.SIGTERM)
                    continue
                done = Path(worker['output']).exists()
                event('FINISH', token=token, complete=done, exit_code=code)
                workers.pop(token)
                if not done and attempts[token] >= 3 and not stopping[0]:
                    failures[token] = dict(attempts=attempts[token], exit_code=code)
            train_done = sum((Path(j['output']) / 'completed.json').exists() for j in plan['jobs'])
            predecessor_ready = all(Path(p).exists() for p in plan['predecessor_training'])
            all_external_accounted = True
            for directory in plan['other_controllers']:
                external_status = json.loads((Path(directory) / 'controller_status.json').read_text())
                live_external = sum(w['kind'] == 'train' and w.get('birth') is not None and birth(w['pid']) == w['birth'] for w in external_status.get('workers', {}).values())
                all_external_accounted &= (external_status.get('phase') == 'complete' or external_status.get('training_complete', 0) + live_external >= external_status.get('expected_training', 0))
            if not stopping[0] and predecessor_ready and all_external_accounted:
                pending = [j for j in plan['jobs'] if not (Path(j['output']) / 'completed.json').exists()
                    and 'train:' + j['id'] not in workers and 'train:' + j['id'] not in failures]
                pending.sort(key=lambda j: (j.get('queue_priority', 0), j['seed'], j['code']))
                used = {w['slot'] for w in [*workers.values(), *external] if w['kind'] == 'train'}
                for slot, (gpu, _) in enumerate(plan['train_slots']):
                    if slot in used or not pending:
                        continue
                    if shutil.disk_usage(plan['artifact_root']).free < 2 * 1024**3:
                        event('WAIT_DISK', free=shutil.disk_usage(plan['artifact_root']).free)
                        continue
                    job = pending.pop(0)
                    spawn('train:' + job['id'], ['-m', job.get('train_module', TRAIN), '--env', job['environment'], '--recipe', job['recipe'],
                          '--seed', str(job['seed']), '--output', job['output']], plan['train_cpus'][slot], gpu,
                          Path(job['output']) / 'completed.json', Path(job['output']) / 'stdout.log', 'train', slot)
            pending, eval_done = [], 0
            for job in plan['jobs']:
                for step in STEPS:
                    for mode in ('lean', 'actor'):
                        path = Path(job['evaluation_directory']) / f'{step}_{mode}.json'
                        token = f"eval:{job['id']}:{step}:{mode}"
                        if path.exists():
                            eval_done += 1
                        elif token not in workers and token not in failures and (Path(job['output']) / f'actor_{step}.pkl').exists():
                            pending.append((token, job, step, mode, path))
            if not stopping[0]:
                used = {w['slot'] for w in [*workers.values(), *external] if w['kind'] == 'eval'}
                for slot, cpus in enumerate(plan['eval_cpus']):
                    if slot in used or not pending:
                        continue
                    # Older controller does not know this queue; give it full
                    # ownership of evaluation CPUs until all its evals finish.
                    predecessor=json.loads((Path(plan['predecessor_root'])/'controller_status.json').read_text())
                    if predecessor.get('evaluations_complete',0) < predecessor.get('expected_evaluations',192):
                        continue
                    token, job, step, mode, output = pending.pop(0)
                    spawn(token, ['-m', job.get('evaluation_module', EVAL), '--run', job['output'], '--step', str(step), '--mode', mode,
                                 '--output', str(output)], cpus, None, output, output.with_suffix('.log'), 'eval', slot)
            complete = train_done == len(plan['jobs']) and eval_done == 6 * len(plan['jobs']) and not workers
            phase = 'complete' if complete else 'stopping' if stopping[0] else 'failed' if failures and not workers else 'waiting_for_predecessor' if not predecessor_ready else 'running'
            atomic(statuspath, dict(phase=phase, pid=os.getpid(), birth=birth(os.getpid()), workers=workers,
                attempts=attempts, failures=failures, training_complete=train_done, expected_training=len(plan['jobs']),
                predecessor_training_remaining=sum(not Path(p).exists() for p in plan['predecessor_training']),
                evaluations_complete=eval_done, expected_evaluations=6 * len(plan['jobs']),
                active_training=sum(w['kind'] == 'train' for w in workers.values()),
                active_evaluation=sum(w['kind'] == 'eval' for w in workers.values()),
                external_active_training=sum(w['kind'] == 'train' for w in external), time=time.time()))
            if complete:
                assert analyze(root)
            elif time.time() - last_analysis > 60:
                analyze(root)
                last_analysis = time.time()
            if phase in ('complete', 'failed') or (stopping[0] and not workers):
                return
            time.sleep(5)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('stage', 'run', 'supervise', 'analyze'))
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--extension', type=Path, default=EXTENSION)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.action == 'stage':
        stage(root, args.extension.resolve())
    elif args.action == 'supervise':
        shared.SELF = SELF
        shared.supervise(root)
    else:
        {'run': run, 'analyze': analyze}[args.action](root)
