"""Queue direct expectile-TD regression after all existing temporal-control training jobs."""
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
from utils.codex.ukjo1.error_propagation.flow_iql_research.default_gamma_pair_n9_v1 import PREFIX, STEPS, atomic, sha, write_csv

ROOT = Path('logs/codex/ukjo1/error_propagation/diagnosis/feq_direct_score_g0999_seed01_20261204_v1')
PREVIOUS = Path('logs/codex/ukjo1/error_propagation/diagnosis/feq_temporal_controls_g0999_seed01_20261204_v1')
ARTIFACTS = Path('/data/sda2/ukjo1/codex/error_propagation/logs/codex/ukjo1/error_propagation/diagnosis/feq_direct_score_g0999_seed01_20261204_v1')
SELF = PREFIX + 'manage_feq_direct_score_v1'
TRAIN = PREFIX + 'train_feq_direct_score_v1'
EVAL = PREFIX + 'evaluate_feq_direct_score_v1'
birth = shared.birth
worker_env = shared.worker_env


def register(root):
    from utils.codex.ukjo1.error_propagation.flow_iql_research import feq_direct_score_core_v1 as core
    root.mkdir(parents=True, exist_ok=True)
    if (root / 'registration.json').exists():
        print('Already registered'); return
    validation = json.loads((root / 'validation/functional.json').read_text())
    assert validation['status'] == 'pass'
    assert validation['core_sha256'] == sha(core.__file__), 'Validation is stale'
    full_width = json.loads((root / 'validation/full_width_artifacts.json').read_text())
    assert full_width['status'] == 'pass' and full_width['core_sha256'] == sha(core.__file__)
    old = json.loads((PREVIOUS / 'registration.json').read_text())
    predecessor_training = [str(Path(j['output']) / 'completed.json') for j in old['jobs']]
    assert len(predecessor_training) == 32
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    assert shutil.disk_usage(ARTIFACTS).free > 40 * 1024**3
    jobs = []
    for code in ('cube2', 'puzzle4', 'hmm', 'scene'):
        for seed in (0, 1):
            reference = next(b for b in old['jobs'] if b['method'] == 'feq9' and b['code'] == code and b['seed'] == seed)
            recipes = core.RECIPES
            for recipe in recipes:
                name = f'{recipe}_{code}_s{seed}'
                jobs.append(dict(id=name, method=recipe, recipe=recipe, code=code, seed=seed,
                    environment=reference['environment'], gamma=.999, output=str(ARTIFACTS / 'runs' / name),
                    evaluation_directory=str(root / 'evaluations' / name)))
    assert len(jobs) == 32
    sources = {str(p): sha(p) for p in core.source_paths()}
    folder = root / 'source'; folder.mkdir(exist_ok=True)
    for name in sources:
        path = Path(name)
        (folder / ('vendor_' + path.name if path.parent.name == 'vendor' else path.name)).write_bytes(path.read_bytes())
    atomic(root / 'registration.json', dict(study='Direct expectile TD versus sample-root FEQ and learned-V B',
        gamma=.999, seeds=[0, 1], width=512, layers=4, batch_size=256, steps=1000000,
        expectile=.9, target_EMA=.005, target_actions=9, actor_label_actions=9, deployment_actions=9,
        methods=dict(feq9='Fresh original FEQ reference: clip AFTER sample root',
            B='Fresh original Flow9 learned-V reference',
            score9='Direct asymmetric TD regression to9 bounded candidate targets; no V; loss factor2',
            feq_clip9='Clipping-order control: ordinary Q MSE to sample root of9 bounded candidate targets'),
        primary_tasks=['cube2','puzzle4'], generalization_controls=['hmm','scene'],
        evaluation_steps=STEPS, episodes=50, first_episode_seed=42,
        aggregation='Within-seed mean of800K/900K/1M; then two-seed mean/sample SD',
        jobs=jobs, source_sha256=sources, created=time.time(),
        artifact_root=str(ARTIFACTS), storage_reason='Checkpoints on data volume; reports/logs at repository logs; no symlinks',
        predecessor_training=predecessor_training, predecessor_root=str(PREVIOUS.resolve()),
        train_slots=[[gpu, local] for local in range(8) for gpu in (0,1)],
        train_cpus=[list(range(i*4,i*4+4)) for i in range(16)],
        eval_cpus=[list(range(64+i*4,68+i*4)) for i in range(8)],
        other_controllers=[str(PREVIOUS.resolve())],
        notes=['No result-based checkpoint selection; two-seed study is exploratory.',
               'score9 vs feq_clip9 uses identical bounded candidate banks before Q training differs.',
               'score9 removes finite-bank root bias in an ideal fixed-target scalar regression; not a general bias-free Q guarantee.',
               'Stochastic transitions and shared features can change the population regression objective versus FEQ.',
               'All rules share a dynamic graph; checkpoint Flow hashes audited.',
               'All32 previous training jobs own GPU slots until complete. No competing scheduler launch.',
               'Related primary reference: https://arxiv.org/abs/2406.04081; this is an adaptation, not a claim of novel expectile TD.']))
    print(json.dumps(dict(registered=len(jobs), artifact_root=str(ARTIFACTS))))


def analyze(root):
    plan = json.loads((root / 'registration.json').read_text())
    rows = []
    for job in plan['jobs']:
        for mode in ('lean', 'actor'):
            scores = []
            for step in STEPS:
                path = Path(job['evaluation_directory']) / f'{step}_{mode}.json'
                if not path.exists(): continue
                record = json.loads(path.read_text())
                assert record['environment'] == job['environment'] and record['training_seed'] == job['seed']
                assert record['step'] == step and record['policy_mode'] == mode and record['n_episodes'] == 50
                assert record['config_sha256'] == sha(Path(job['output']) / 'config.json')
                scores.append(100*record['success_rate'])
            rows.append(dict(method=job['method'],code=job['code'],seed=job['seed'],deployment=mode,
                points=len(scores),mean_success_pct=statistics.mean(scores) if len(scores)==3 else ''))
    summary=[]
    for code in ('cube2','puzzle4','hmm','scene'):
        for method in ('feq9','B','score9','feq_clip9'):
            for mode in ('lean','actor'):
                selected=sorted((r for r in rows if r['code']==code and r['method']==method and r['deployment']==mode and r['points']==3),key=lambda r:r['seed'])
                if len(selected)!=2: continue
                vals=[r['mean_success_pct'] for r in selected]
                summary.append(dict(code=code,method=method,deployment=mode,mean=statistics.mean(vals),
                    sample_sd=statistics.stdev(vals),seed0=vals[0],seed1=vals[1]))
    audits=[]
    for code in ('cube2','puzzle4','hmm','scene'):
        for seed in (0,1):
            selected=[j for j in plan['jobs'] if j['code']==code and j['seed']==seed]
            for step in range(100000, 1000001, 100000):
                hashes={}
                for job in selected:
                    path=Path(job['output'])/f'parameter_hashes_{step}.json'
                    if path.exists(): hashes[job['method']]=json.loads(path.read_text())['hashes']['modules_actor_flow']
                if len(hashes)>1: audits.append(dict(code=code,seed=seed,step=step,hashes=hashes,all_equal=len(set(hashes.values()))==1))
    folder=root/'analysis';folder.mkdir(exist_ok=True)
    write_csv(folder/'per_seed_results.csv',rows)
    if summary: write_csv(folder/'task_mean_sd.csv',summary)
    atomic(folder/'flow_identity.json',audits)
    complete=len(summary)==32 and all((Path(j['output'])/'completed.json').exists() for j in plan['jobs'])
    atomic(folder/'summary.json',dict(complete=complete,complete_cells=len(summary),expected_cells=32,
        flow_identity_all_observed_equal=all(a['all_equal'] for a in audits) if audits else None,time=time.time()))
    if complete:
        lines=['FEQ direct score controls: gamma.999, seed0/1,512x4;800K/900K/1M each50episodes.',
               'method | task | deployment | mean +/- sample SD']
        lines += [f"{r['method']} | {r['code']} | {r['deployment']} | {r['mean']:.2f} +/- {r['sample_sd']:.2f}" for r in summary]
        (folder/'RESULTS_KO.txt').write_text('\n'.join(lines)+'\n')
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import numpy as np
        methods=('feq9','B','score9','feq_clip9')
        for mode in ('lean','actor'):
            fig,axes=plt.subplots(1,4,figsize=(13,3.7),sharey=True)
            for ax,code in zip(axes,('cube2','puzzle4','hmm','scene')):
                selected=[next(r for r in summary if r['code']==code and r['method']==m and r['deployment']==mode) for m in methods]
                positions=np.arange(len(methods))
                ax.bar(positions,[r['mean'] for r in selected],yerr=[r['sample_sd'] for r in selected],capsize=3,
                       color=['#0072b2','#d55e00','#009e73','#999999'])
                for i,r in enumerate(selected):ax.scatter([i-.08,i+.08],[r['seed0'],r['seed1']],c='black',s=14,zorder=3)
                ax.set_xticks(positions,methods,rotation=35,ha='right');ax.set_title(code)
                ax.set_ylim(0,105);ax.grid(axis='y',alpha=.2)
            axes[0].set_ylabel('Success (%)')
            fig.suptitle(f'{mode}: 800K/900K/1M mean per seed; dots=seeds0/1, bars=mean +/- sample SD')
            fig.tight_layout();fig.savefig(folder/f'success_{mode}.png',dpi=180);plt.close(fig)
    return complete

def run(root):
    plan = json.loads((root / 'registration.json').read_text())
    for path, digest in plan['source_sha256'].items():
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
            if not stopping[0] and predecessor_ready:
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
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('register','run','supervise','analyze'))
    parser.add_argument('--root',type=Path,default=ROOT)
    args=parser.parse_args()
    shared.SELF=SELF
    if args.action=='supervise': shared.supervise(args.root.resolve())
    else: {'register':register,'run':run,'analyze':analyze}[args.action](args.root.resolve())
