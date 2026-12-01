"""Register, supervise, evaluate and summarize gamma-0.995 learned-V controls."""
import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import time

from utils.codex.ukjo1.error_propagation.flow_iql_research.default_gamma_pair_n9_v1 import (
    FAMILIES, PREFIX, STEPS, atomic, sha, write_csv,
)

ROOT = Path('logs/codex/ukjo1/error_propagation/diagnosis/feq_learned_v_target_ablation_g0995_seed01_20261201_v1')
BASELINE = Path('logs/codex/ukjo1/error_propagation/diagnosis/feq_width512_default10_g995_g999_seed01_20261127_v1')
OTHER = Path('logs/codex/ukjo1/error_propagation/diagnosis/feq_learned_v_target_ablation_g0999_seed01_20261129_v1')
TRAIN = PREFIX + 'train_feq_learned_v_target_g995_v1'
EVAL = PREFIX + 'evaluate_feq_learned_v_target_g995_v1'
SELF = PREFIX + 'manage_feq_learned_v_target_g995_v1'


def birth(pid):
    try:
        fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
        return None if fields[0] == 'Z' else fields[19]
    except (FileNotFoundError, PermissionError):
        return None


def worker_env(gpu=None):
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
               TF_NUM_INTRAOP_THREADS='1', TF_NUM_INTEROP_THREADS='1', MUJOCO_GL='egl',
               PYTHONUNBUFFERED='1', PYTHONHASHSEED='0', XLA_PYTHON_CLIENT_MEM_FRACTION='0.1')
    if gpu is None:
        env.update(CUDA_VISIBLE_DEVICES='', JAX_PLATFORMS='cpu', XLA_PYTHON_CLIENT_PREALLOCATE='false')
    else:
        env['CUDA_VISIBLE_DEVICES'] = str(gpu)
        env['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'true'
        env.pop('JAX_PLATFORMS', None)
        env.pop('JAX_PLATFORM_NAME', None)
    return env


def register(root):
    from utils.codex.ukjo1.error_propagation.flow_iql_research import feq_learned_v_target_g995_core_v1 as core
    root.mkdir(parents=True, exist_ok=True)
    path = root / 'registration.json'
    if path.exists():
        print('Already registered:', path)
        return
    previous = json.loads((BASELINE / 'registration.json').read_text())
    assert json.loads((BASELINE / 'analysis/summary.json').read_text())['complete']
    prior = [r for r in previous['jobs'] + previous['reused_width512'] if r['gamma'] == .995]
    assert len(prior) == 20
    baselines = []
    for ref in prior:
        run = Path(ref['output'])
        conf = json.loads((run / 'config.json').read_text())
        cfg = conf['identity']['config']
        assert (run / 'completed.json').exists()
        assert cfg['discount'] == .995 and cfg['expectile'] == .9
        assert cfg['actor_hidden_dims'] == cfg['value_hidden_dims'] == [512] * 4
        assert cfg['batch_size'] == 256 and cfg['backup_samples'] == 9
        records = []
        for mode in ('lean', 'actor'):
            for step in STEPS:
                ev = (Path(ref['evaluation_directory']) / f'{step}_{mode}.json'
                      if 'evaluation_directory' in ref else
                      Path(next(r['path'] for r in ref['evaluations'] if r['mode'] == mode and r['step'] == step)))
                record = json.loads(ev.read_text())
                assert record['environment'] == ref['environment'] and record['training_seed'] == ref['seed']
                assert record['step'] == step and record['policy_mode'] == mode
                assert record['n_episodes'] == 50 and record['first_episode_seed'] == 42
                records.append(dict(mode=mode, step=step, path=str(ev), sha256=sha(ev),
                                    success_pct=100 * record['success_rate']))
        baselines.append(dict(code=ref['code'], environment=ref['environment'], seed=ref['seed'],
                              run=str(run), config_sha256=sha(run / 'config.json'), evaluations=records))
    assert {(r['environment'], r['seed']) for r in baselines} == {
        (env, seed) for _, env in FAMILIES for seed in (0, 1)}

    jobs = []
    for code, env in FAMILIES:
        for seed in (0, 1):
            for mode, recipe in (('A', 'g995_w512_v_data'), ('B', 'g995_w512_v_flow9')):
                cfg = core.config_for(env, recipe)
                assert cfg['actor_hidden_dims'] == cfg['value_hidden_dims'] == (512,) * 4
                assert cfg['discount'] == .995 and cfg['batch_size'] == 256
                name = f'{mode}_{code}_s{seed}'
                jobs.append(dict(id=name, method=mode, code=code, environment=env,
                                 gamma=.995, seed=seed, recipe=recipe,
                                 output=str(root / 'runs' / name),
                                 evaluation_directory=str(root / 'evaluations' / name)))
    assert len(jobs) == 40
    sources = {str(p): sha(p) for p in core.source_paths()}
    folder = root / 'source'
    folder.mkdir(exist_ok=True)
    for source in sources:
        p = Path(source)
        (folder / ('vendor_' + p.name if p.parent.name == 'vendor' else p.name)).write_bytes(p.read_bytes())
    plan = dict(study='FEQ learned V target ablation, width512 default10 gamma .995 seeds0/1',
                methods={'FEQ': 'finite 9-action expectile bootstrap',
                         'A': 'learned V, data-action expectile regression',
                         'B': 'learned V, 9-flow-action expectile regression'},
                training_steps=1000000, width=512, seeds=[0, 1], gamma=.995, tau=.9,
                batch_transitions=256, value_teacher_actions={'A': 1, 'B': 9},
                head_aggregation='min for AntMaze, mean for all other tasks',
                V_optimizer='separate Adam .0003, one update per Q step',
                Q_target='pre-update V, clipped to known return bounds',
                evaluation_steps=STEPS, episodes=50, first_episode_seed=42,
                aggregation='mean of 800K/900K/1M within seed; then mean and sample SD across seeds',
                baseline=baselines, jobs=jobs, source_sha256=sources,
                train_slots=[[gpu, local] for local in range(8) for gpu in (0, 1)],
                train_cpus=[list(range(i * 4, i * 4 + 4)) for i in range(16)],
                eval_cpus=[list(range(64 + i * 4, 68 + i * 4)) for i in range(8)],
                shared_slots_with_g999=str(OTHER),
                scheduling='Never use a GPU/CPU slot occupied by the gamma-.999 study')
    atomic(path, plan)
    print(json.dumps(dict(new_training=len(jobs), reused_baseline=len(baselines))))


def analyze(root):
    plan = json.loads((root / 'registration.json').read_text())
    rows = []
    for baseline in plan['baseline']:
        assert sha(baseline['run'] + '/config.json') == baseline['config_sha256']
        for mode in ('lean', 'actor'):
            records = [r for r in baseline['evaluations'] if r['mode'] == mode]
            assert len(records) == 3
            for r in records:
                assert sha(r['path']) == r['sha256']
            values = [r['success_pct'] for r in records]
            rows.append(dict(method='FEQ', code=baseline['code'], environment=baseline['environment'],
                             seed=baseline['seed'], deployment=mode, points=3,
                             success_800K=values[0], success_900K=values[1], success_1M=values[2],
                             last3_success_pct=statistics.mean(values), run=baseline['run']))
    for job in plan['jobs']:
        confpath = Path(job['output']) / 'config.json'
        if not confpath.exists():
            continue
        conf = json.loads(confpath.read_text())
        ident = conf['identity']
        assert ident['environment'] == job['environment'] and ident['seed'] == job['seed']
        assert ident['recipe'] == job['recipe'] and ident['config']['value_hidden_dims'] == [512] * 4
        for mode in ('lean', 'actor'):
            values = {}
            for step in STEPS:
                p = Path(job['evaluation_directory']) / f'{step}_{mode}.json'
                if not p.exists():
                    continue
                r = json.loads(p.read_text())
                assert r['environment'] == job['environment'] and r['training_seed'] == job['seed']
                assert r['step'] == step and r['policy_mode'] == mode and r['n_episodes'] == 50
                assert r['checkpoint_sha256'] == sha(Path(job['output']) / f'checkpoint_{step}.pkl')
                values[step] = 100 * r['success_rate']
            rows.append(dict(method=job['method'], code=job['code'], environment=job['environment'],
                             seed=job['seed'], deployment=mode, points=len(values),
                             success_800K=values.get(800000, ''), success_900K=values.get(900000, ''),
                             success_1M=values.get(1000000, ''),
                             last3_success_pct=statistics.mean(values.values()) if len(values) == 3 else '',
                             run=job['output']))
    folder = root / 'analysis'
    folder.mkdir(exist_ok=True)
    write_csv(folder / 'per_seed_results.csv', rows)
    summary = []
    for code, env in FAMILIES:
        for mode in ('lean', 'actor'):
            for method in ('FEQ', 'A', 'B'):
                selected = sorted((r for r in rows if r['code'] == code and r['deployment'] == mode
                                   and r['method'] == method and r['points'] == 3), key=lambda r: r['seed'])
                if len(selected) != 2:
                    continue
                values = [r['last3_success_pct'] for r in selected]
                summary.append(dict(code=code, environment=env, deployment=mode, method=method,
                                    mean_success_pct=statistics.mean(values), sample_sd_pct=statistics.stdev(values),
                                    seed0_success_pct=values[0], seed1_success_pct=values[1]))
    if summary:
        write_csv(folder / 'task_mean_sd.csv', summary)
    complete = len(summary) == 60 and all((Path(j['output']) / 'completed.json').exists() for j in plan['jobs'])
    atomic(folder / 'summary.json', dict(complete=complete, complete_cells=len(summary), expected_cells=60,
                                        time=time.time()))
    if complete:
        lines = ['FEQ learned-V target ablation: width512, default10, gamma=.995, seeds0/1',
                 '각 시드 800K/900K/1M 성공률 평균; 표준편차는 학습 시드 간 sample SD.',
                 'FEQ=기존 9-action finite expectile; A=데이터 행동의 Q로 V 회귀; B=Flow 행동 9개의 Q로 V 회귀.', '']
        for mode in ('lean', 'actor'):
            lines.append(mode)
            for code, _ in FAMILIES:
                vals = [next(r for r in summary if r['code'] == code and r['deployment'] == mode and r['method'] == m)
                        for m in ('FEQ', 'A', 'B')]
                lines.append(code + ' | ' + ' | '.join(f"{m}: {r['mean_success_pct']:.2f} ± {r['sample_sd_pct']:.2f}"
                                                         for m, r in zip(('FEQ', 'A', 'B'), vals)))
            for method in ('FEQ', 'A', 'B'):
                group = [r for r in summary if r['deployment'] == mode and r['method'] == method]
                lines.append(f"macro {method}: {statistics.mean(r['mean_success_pct'] for r in group):.2f}")
            lines.append('')
        (folder / 'RESULTS_KO.txt').write_text('\n'.join(lines) + '\n')
    return complete


def run(root):
    plan = json.loads((root / 'registration.json').read_text())
    for p, digest in plan['source_sha256'].items():
        assert sha(p) == digest, p
    with (root / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        statuspath = root / 'controller_status.json'
        old = json.loads(statuspath.read_text()) if statuspath.exists() else {}
        workers = old.get('workers', {})
        attempts = old.get('attempts', {})
        failures = old.get('failures', {})
        children, stopping = {}, [False]

        def stop(signum, frame):
            stopping[0] = True
        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)

        def event(kind, **fields):
            with (root / 'events.jsonl').open('a') as stream:
                stream.write(json.dumps(dict(kind=kind, time=time.time(), **fields)) + '\n')

        def spawn(token, cmd, cpus, gpu, output, logpath, kind, slot):
            logpath.parent.mkdir(parents=True, exist_ok=True)
            with logpath.open('a') as stream:
                child = subprocess.Popen(['taskset', '-c', ','.join(map(str, cpus)), sys.executable, '-u', *cmd],
                                         env=worker_env(gpu), stdin=subprocess.DEVNULL, stdout=stream,
                                         stderr=subprocess.STDOUT, start_new_session=True)
            children[token] = child
            attempts[token] = attempts.get(token, 0) + 1
            workers[token] = dict(pid=child.pid, birth=birth(child.pid), kind=kind, slot=slot,
                                  gpu=gpu, output=str(output), started=time.time())
            event('START', token=token, pid=child.pid, gpu=gpu, slot=slot, attempt=attempts[token])

        while True:
            stopping[0] |= (root / 'STOP').exists()
            # The gamma-.999 controller uses the same physical GPU/CPU slot map.
            # Its live slots are reserved before launching new gamma-.995 jobs.
            other_path = OTHER / 'controller_status.json'
            other = json.loads(other_path.read_text()) if other_path.exists() else {}
            other_workers = other.get('workers', {}).values()
            external_train_slots = {
                w['slot'] for w in other_workers if w['kind'] == 'train'
                and w.get('birth') is not None and birth(w['pid']) == w['birth']
            }
            external_eval_slots = {
                w['slot'] for w in other_workers if w['kind'] == 'eval'
                and w.get('birth') is not None and birth(w['pid']) == w['birth']
            }
            for token, w in list(workers.items()):
                child = children.get(token)
                code = child.poll() if child is not None else None
                if w['birth'] is not None and birth(w['pid']) == w['birth']:
                    if stopping[0]:
                        os.kill(w['pid'], signal.SIGTERM)
                    continue
                done = Path(w['output']).exists()
                event('FINISH', token=token, complete=done, exit_code=code)
                workers.pop(token)
                if not done and attempts[token] >= 3 and not stopping[0]:
                    failures[token] = dict(attempts=attempts[token], exit_code=code)

            train_done = sum((Path(j['output']) / 'completed.json').exists() for j in plan['jobs'])
            if not stopping[0]:
                pending = [j for j in plan['jobs'] if not (Path(j['output']) / 'completed.json').exists()
                           and 'train:' + j['id'] not in workers and 'train:' + j['id'] not in failures]
                pending.sort(key=lambda j: (j['seed'], j['code'], j['method']))
                used = {w['slot'] for w in workers.values() if w['kind'] == 'train'} | external_train_slots
                for slot, (gpu, _) in enumerate(plan['train_slots']):
                    if slot in used or not pending:
                        continue
                    j = pending.pop(0)
                    cmd = ['-m', TRAIN, '--env', j['environment'], '--recipe', j['recipe'],
                           '--seed', str(j['seed']), '--output', j['output']]
                    spawn('train:' + j['id'], cmd, plan['train_cpus'][slot], gpu,
                          Path(j['output']) / 'completed.json', Path(j['output']) / 'stdout.log', 'train', slot)

            eval_pending, eval_done = [], 0
            for j in plan['jobs']:
                for step in STEPS:
                    for mode in ('lean', 'actor'):
                        output = Path(j['evaluation_directory']) / f'{step}_{mode}.json'
                        token = f"eval:{j['id']}:{step}:{mode}"
                        if output.exists():
                            eval_done += 1
                        elif token not in workers and token not in failures and (Path(j['output']) / f'actor_{step}.pkl').exists():
                            eval_pending.append((token, j, step, mode, output))
            if not stopping[0]:
                used = {w['slot'] for w in workers.values() if w['kind'] == 'eval'} | external_eval_slots
                for slot, cpus in enumerate(plan['eval_cpus']):
                    if slot in used or not eval_pending:
                        continue
                    token, j, step, mode, output = eval_pending.pop(0)
                    spawn(token, ['-m', EVAL, '--run', j['output'], '--step', str(step),
                                  '--mode', mode, '--output', str(output)], cpus, None,
                          output, output.with_suffix('.log'), 'eval', slot)

            complete = train_done == 40 and eval_done == 240 and not workers
            phase = 'complete' if complete else 'stopping' if stopping[0] else 'failed' if failures and not workers else 'running'
            status = dict(phase=phase, pid=os.getpid(), birth=birth(os.getpid()), workers=workers,
                          attempts=attempts, failures=failures,
                          training_complete=train_done, expected_training=40,
                          evaluations_complete=eval_done, expected_evaluations=240,
                          active_training=sum(w['kind'] == 'train' for w in workers.values()),
                          active_evaluation=sum(w['kind'] == 'eval' for w in workers.values()), time=time.time())
            atomic(statuspath, status)
            if complete:
                assert analyze(root)
            if phase in ('complete', 'failed') or (stopping[0] and not workers):
                return
            time.sleep(5)


def supervise(root):
    with (root / 'supervisor.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while not (root / 'STOP').exists():
            p = root / 'controller_status.json'
            status = json.loads(p.read_text()) if p.exists() else {}
            if status.get('phase') in ('complete', 'failed'):
                atomic(root / 'supervisor_status.json', dict(phase=status['phase'], pid=os.getpid(), time=time.time()))
                return
            if status.get('birth') is not None and birth(status['pid']) == status['birth']:
                time.sleep(10)
                continue
            with (root / 'controller_stdout.log').open('a') as stream:
                child = subprocess.Popen([sys.executable, '-u', '-m', SELF, 'run', '--root', str(root)],
                                         stdin=subprocess.DEVNULL, stdout=stream,
                                         stderr=subprocess.STDOUT, start_new_session=True)
            atomic(root / 'supervisor_status.json', dict(phase='running', pid=os.getpid(), controller_pid=child.pid,
                                                        time=time.time()))
            while child.poll() is None:
                time.sleep(10)
            time.sleep(15)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('register', 'run', 'supervise', 'analyze'))
    parser.add_argument('--root', type=Path, default=ROOT)
    args = parser.parse_args()
    {'register': register, 'run': run, 'supervise': supervise, 'analyze': analyze}[args.action](args.root.resolve())


if __name__ == '__main__':
    main()
