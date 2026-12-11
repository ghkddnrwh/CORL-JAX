"""Register, run and report N=6/12 coupled-count FEQ; reuse existing N9 only."""
import argparse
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
from utils.codex.ukjo1.error_propagation.flow_iql_research import manage_feq_learned_v_target_g995_v1 as shared
from utils.codex.ukjo1.error_propagation.flow_iql_research.default_gamma_pair_n9_v1 import PREFIX, STEPS, FAMILIES, atomic, sha, write_csv

ROOT = Path('logs/codex/ukjo1/error_propagation/diagnosis/feq_coupled_n6_n12_k_equals_n_default10_g995_g999_seed01_20261207_v2')
ARTIFACTS = Path('/data/sda2/ukjo1/codex/error_propagation') / ROOT
PREVIOUS = ROOT.parent / 'feq_direct_score_g0999_seed01_20261204_v1'
N9 = ROOT.parent / 'feq_width512_default10_g995_g999_seed01_20261127_v1'
SUPERSEDED = ROOT.parent / 'feq_coupled_n6_n12_default10_g995_g999_seed01_20261207_v1'
SELF = PREFIX + 'manage_feq_coupled_samples_v2'
TRAIN = PREFIX + 'train_feq_coupled_samples_v2'
EVAL = PREFIX + 'evaluate_feq_coupled_samples_v2'
birth = shared.birth
worker_env = shared.worker_env


def register(root):
    from utils.codex.ukjo1.error_propagation.flow_iql_research import feq_coupled_samples_core_v2 as core
    root.mkdir(parents=True, exist_ok=True)
    if (root / 'registration.json').exists():
        print('Already registered; no duplicate jobs created.')
        return
    for name in ('functional.json', 'full_width_gpu.json'):
        validation = json.loads((root / 'validation' / name).read_text())
        assert validation['status'] == 'pass' and validation['core_sha256'] == sha(core.__file__)
    assert (SUPERSEDED / 'STOP').exists(), 'Stop the superseded fixed-K9 queue first'
    obsolete = json.loads((SUPERSEDED / 'controller_status.json').read_text())
    assert not any(w.get('birth') is not None and birth(w['pid']) == w['birth'] for w in obsolete.get('workers', {}).values())
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    assert shutil.disk_usage(ARTIFACTS).free > 80 * 1024 ** 3
    jobs = []
    for code, environment in FAMILIES:
        for gamma, tag in ((.995, '995'), (.999, '999')):
            for n in (6, 12):
                for seed in (0, 1):
                    name = f'g{tag}_n{n}_{code}_s{seed}'
                    jobs.append(dict(id=name, method=f'coupled_n{n}', recipe=f'g{tag}_n{n}',
                        code=code, environment=environment, gamma=gamma, n=n, seed=seed,
                        bootstrap_samples=n, actor_label_samples=n, deployment_flow_samples=n, MDN_components=n,
                        output=str(ARTIFACTS / 'runs' / name),
                        evaluation_directory=str(root / 'evaluations' / name)))
    expected = {(e, g, n, s) for _, e in FAMILIES for g in (.995, .999) for n in (6, 12) for s in (0, 1)}
    assert len(jobs) == len(expected) == 80
    assert {(j['environment'], j['gamma'], j['n'], j['seed']) for j in jobs} == expected
    # Existing N9 runs are references, never newly queued training or copied checkpoints.
    old = json.loads((N9 / 'registration.json').read_text())
    assert json.loads((N9 / 'analysis' / 'summary.json').read_text())['complete']
    references = []
    for original in old['jobs'] + old['reused_width512']:
        output = Path(original['output'])
        conf = json.loads((output / 'config.json').read_text())
        cfg = conf['identity']['config']
        assert cfg['backup_samples'] == cfg['num_samples'] == cfg['onestep_specification']['mixture_components'] == 9
        assert cfg['value_hidden_dims'] == cfg['actor_hidden_dims'] == [512] * 4
        assert conf['identity']['seed'] in (0, 1)
        assert json.loads((output / 'completed.json').read_text())['step'] == 1000000
        if 'evaluation_directory' in original:
            paths = [dict(mode=m, step=t, path=str(Path(original['evaluation_directory']) / f'{t}_{m}.json'))
                     for m in ('lean', 'actor') for t in STEPS]
        else:
            paths = [dict(mode=r['mode'], step=r['step'], path=r['path']) for r in original['evaluations']]
        for record in paths:
            value = json.loads(Path(record['path']).read_text())
            assert value['config_sha256'] == sha(output / 'config.json')
            assert value['training_seed'] == conf['identity']['seed']
            record['sha256'] = sha(record['path'])
        references.append(dict(code=original['code'], environment=conf['identity']['environment'],
            gamma=cfg['discount'], seed=conf['identity']['seed'], n=9, output=str(output),
            config_sha256=sha(output / 'config.json'), evaluations=paths))
    assert len(references) == 40
    assert len({(r['environment'], r['gamma'], r['seed']) for r in references}) == 40
    sources = {str(p): sha(p) for p in core.source_paths()}
    folder = root / 'source'
    folder.mkdir(exist_ok=True)
    for name in sources:
        p = Path(name)
        (folder / ('vendor_' + p.name if p.parent.name == 'vendor' else p.name)).write_bytes(p.read_bytes())
    (folder / Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    scheduler_sources = {str(Path(__file__).resolve()): sha(__file__)}
    atomic(root / 'registration.json', dict(study='FEQ bootstrap/teacher/deployment candidate counts and MDN components all equal N',
        gamma=[.995, .999], sample_counts=[6, 12], seeds=[0, 1], width=512, layers=4,
        batch_size=256, steps=1000000, expectile=.9, target_EMA=.005, learning_rate=.0003,
        flow_steps=10, MDN_components='equals_N', head_aggregation='min for AntMaze; mean for other tasks',
        teacher_and_deployment_head_aggregation='min', clipping=True,
        jobs=jobs, reference_n9=references, reference_policy='Existing results only; no N9/B retraining',
        methods=['coupled_n6', 'coupled_n12'],
        evaluation_steps=STEPS, episodes=50, first_episode_seed=42,
        aggregation='800K/900K/1M mean within each training seed, then mean and sample SD across seeds0/1',
        source_sha256=sources, scheduler_source_sha256=scheduler_sources,
        created=time.time(), artifact_root=str(ARTIFACTS), supersedes_fixed_K9=str(SUPERSEDED.resolve()),
        predecessor_training=[], predecessor_root=str(PREVIOUS.resolve()),
        train_slots=[[gpu, local] for local in range(8) for gpu in (0, 1)],
        train_cpus=[list(range(i * 4, i * 4 + 4)) for i in range(16)],
        eval_cpus=[list(range(64 + i * 4, 68 + i * 4)) for i in range(8)],
        other_controllers=[str(PREVIOUS.resolve())],
        notes=['All three candidate counts and MDN components K change together; not a bootstrap-only or fixed-capacity ablation.',
               'MDN likelihood loss is unchanged; its output layer has N mixture components.',
               'Lean execution cost grows with N; not an equal-deployment-compute comparison.',
               'Earlier study keeps its occupied GPU/CPU slots; this queue fills only remaining slots.',
               'No A/B or N9 reference is retrained. No outcome-based checkpoint selection.']))
    print(json.dumps(dict(training_jobs=80, reference_only_n9=40, expected_new_evaluations=480)))


def analyze(root):
    plan = json.loads((root / 'registration.json').read_text())
    rows = []
    for job in plan['jobs']:
        for mode in ('lean', 'actor'):
            values = {}
            for step in STEPS:
                path = Path(job['evaluation_directory']) / f'{step}_{mode}.json'
                if not path.exists():
                    continue
                r = json.loads(path.read_text())
                assert r['environment'] == job['environment'] and r['training_seed'] == job['seed']
                assert r['step'] == step and r['policy_mode'] == mode and r['n_episodes'] == 50
                assert r['bootstrap_samples'] == r['actor_label_samples'] == r['lean_deployment_samples'] == r['MDN_components'] == job['n']
                assert r['config_sha256'] == sha(Path(job['output']) / 'config.json')
                values[step] = 100 * r['success_rate']
            rows.append(dict(code=job['code'], gamma=job['gamma'], n=job['n'], k=job['n'], seed=job['seed'],
                deployment=mode, origin='new', points=len(values),
                mean_success_pct=statistics.mean(values.values()) if len(values) == 3 else '',
                run_directory=job['output']))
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
            rows.append(dict(code=ref['code'], gamma=ref['gamma'], n=9, k=9, seed=ref['seed'],
                deployment=mode, origin='reference_only', points=3,
                mean_success_pct=statistics.mean(values), run_directory=ref['output']))
    summary = []
    for code, _ in FAMILIES:
        for gamma in plan['gamma']:
            for n in (6, 9, 12):
                for mode in ('lean', 'actor'):
                    selected = sorted((r for r in rows if r['code'] == code and r['gamma'] == gamma
                        and r['n'] == n and r['deployment'] == mode and r['points'] == 3), key=lambda r: r['seed'])
                    if [r['seed'] for r in selected] != [0, 1]:
                        continue
                    vals = [r['mean_success_pct'] for r in selected]
                    summary.append(dict(code=code, gamma=gamma, n=n, k=n, deployment=mode,
                        mean=statistics.mean(vals), sample_sd=statistics.stdev(vals), seed0=vals[0], seed1=vals[1]))
    folder = root / 'analysis'
    folder.mkdir(exist_ok=True)
    write_csv(folder / 'per_seed_results.csv', rows)
    write_csv(folder / 'task_mean_sd.csv', summary)
    evals = sum(r['points'] for r in rows if r['origin'] == 'new')
    complete = evals == 480 and all((Path(j['output']) / 'completed.json').exists() for j in plan['jobs'])
    atomic(folder / 'summary.json', dict(complete=complete, new_evaluations=evals, expected_new_evaluations=480,
        complete_cells=len(summary), expected_cells=120, reference_n9_runs=40, time=time.time()))
    if complete:
        lines = ['FEQ N=K coupled across bootstrap/MDN labels/Lean/MDN components: gamma.995/.999, seed0/1, width512x4.',
                 'Existing N9 reference reused. 800K/900K/1M mean; sample SD across training seeds.',
                 'task | gamma | N | deployment | mean +/- SD']
        lines += [f"{r['code']} | {r['gamma']} | {r['n']} | {r['deployment']} | {r['mean']:.2f} +/- {r['sample_sd']:.2f}"
                  for r in summary]
        (folder / 'RESULTS_KO.txt').write_text('\n'.join(lines) + '\n')
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        for gamma in plan['gamma']:
            for mode in ('lean', 'actor'):
                fig, axes = plt.subplots(2, 5, figsize=(15, 6), sharey=True)
                for ax, (code, _) in zip(axes.flat, FAMILIES):
                    data = [next(r for r in summary if r['code'] == code and r['gamma'] == gamma
                                 and r['deployment'] == mode and r['n'] == n) for n in (6, 9, 12)]
                    ax.errorbar([6, 9, 12], [r['mean'] for r in data],
                        yerr=[r['sample_sd'] for r in data], marker='o', capsize=3)
                    for seed, shift in ((0, -.12), (1, .12)):
                        ax.scatter([6 + shift, 9 + shift, 12 + shift],
                                   [r[f'seed{seed}'] for r in data], s=12, c='black')
                    ax.set_title(code)
                    ax.set_xticks([6, 9, 12])
                    ax.set_ylim(0, 105)
                    ax.grid(alpha=.2)
                fig.suptitle(f'Coupled N=K: gamma={gamma}, {mode}; mean +/- sample SD, dots=seeds')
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
                pending.sort(key=lambda j: (j['seed'], j['code']))
                used = {w['slot'] for w in [*workers.values(), *external] if w['kind'] == 'train'}
                for slot, (gpu, _) in enumerate(plan['train_slots']):
                    if slot in used or not pending:
                        continue
                    if shutil.disk_usage(plan['artifact_root']).free < 2 * 1024**3:
                        event('WAIT_DISK', free=shutil.disk_usage(plan['artifact_root']).free)
                        continue
                    job = pending.pop(0)
                    spawn('train:' + job['id'], ['-m', TRAIN, '--env', job['environment'], '--recipe', job['recipe'],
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
                    spawn(token, ['-m', EVAL, '--run', job['output'], '--step', str(step), '--mode', mode,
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
    parser.add_argument('action', choices=('register', 'run', 'supervise', 'analyze'))
    parser.add_argument('--root', type=Path, default=ROOT)
    args = parser.parse_args()
    shared.SELF = SELF
    if args.action == 'supervise':
        shared.supervise(args.root.resolve())
    else:
        {'register': register, 'run': run, 'analyze': analyze}[args.action](args.root.resolve())
