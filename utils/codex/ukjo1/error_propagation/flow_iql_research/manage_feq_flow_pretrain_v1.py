"""Keep pretrained-Flow FEQ jobs and their CPU evaluations running to completion."""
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

from utils.codex.ukjo1.error_propagation.flow_iql_research.default_gamma_pair_n9_v1 import (
    FAMILIES, PREFIX, STEPS, atomic, sha, write_csv,
)
from utils.codex.ukjo1.error_propagation.flow_iql_research import manage_feq_learned_v_target_g995_v1 as shared

from utils.codex.ukjo1.error_propagation.flow_iql_research.log_paths import DIAGNOSIS_ROOT

ROOT = DIAGNOSIS_ROOT / 'feq_flow_pretrain_g0995_seed01_20261202_v1'
PRIOR = DIAGNOSIS_ROOT / 'feq_learned_v_target_ablation_g0995_seed01_20261201_v1'
OTHER_ROOTS = (PRIOR, shared.OTHER)
TRAIN = PREFIX + 'train_feq_flow_pretrain_v1'
EVAL = PREFIX + 'evaluate_feq_flow_pretrain_v1'
SELF = PREFIX + 'manage_feq_flow_pretrain_v1'
birth = shared.birth
worker_env = shared.worker_env


def register(root):
    from utils.codex.ukjo1.error_propagation.flow_iql_research import feq_flow_pretrain_core_v1 as core
    root.mkdir(parents=True, exist_ok=True)
    path = root / 'registration.json'
    if path.exists():
        print('Already registered', path)
        return
    previous = json.loads((PRIOR / 'registration.json').read_text())
    baseline = previous['baseline']
    assert len(baseline) == 20
    for item in baseline:
        assert sha(Path(item['run']) / 'config.json') == item['config_sha256']
        cfg = json.loads((Path(item['run']) / 'config.json').read_text())['identity']['config']
        assert cfg['discount'] == .995 and cfg['value_hidden_dims'] == cfg['actor_hidden_dims'] == [512] * 4
        assert cfg['backup_samples'] == 9 and cfg['expectile'] == .9
        for record in item['evaluations']:
            assert sha(record['path']) == record['sha256']
    jobs = []
    for code, environment in FAMILIES:
        for seed in (0, 1):
            name = f'pretrained_{code}_s{seed}'
            jobs.append(dict(id=name, method='pretrained', code=code, environment=environment,
                seed=seed, gamma=.995, recipe=core.RECIPES[0], output=str(root / 'runs' / name),
                evaluation_directory=str(root / 'evaluations' / name)))
    sources = {str(p): sha(p) for p in core.source_paths()}
    folder = root / 'source'
    folder.mkdir(exist_ok=True)
    for source in sources:
        p = Path(source)
        (folder / ('vendor_' + p.name if p.parent.name == 'vendor' else p.name)).write_bytes(p.read_bytes())
    plan = dict(study='FEQ BC Flow pretraining then freezing, default10 gamma.995 seeds0/1',
        gamma=.995, expectile=.9, seeds=[0, 1], width=512, layers=4,
        flow_pretrain_steps=1000000, q_actor_training_steps=1000000,
        batch_size=256, lr=.0003, target_EMA=.005, samples=9,
        matching_budget='Each method performs1M Flow updates and1M Q/MDN updates; staged schedule has sequential phases.',
        transition='Copy only pretrained BC Flow into fresh seeded FEQ; Q,targetQ,MDN,RNGs and optimizer clocks start from their original initial states.',
        frozen_check='Probe exact Flow parameter equality every1000 Q updates and verify final SHA256.',
        evaluation_steps=STEPS, episodes=50, first_episode_seed=42,
        aggregation='mean800K/900K/1M per seed, then mean and sample SD across seeds; equal task macro',
        baseline=baseline, jobs=jobs, source_sha256=sources,
        train_slots=[[gpu, local] for local in range(8) for gpu in (0, 1)],
        train_cpus=[list(range(i * 4, i * 4 + 4)) for i in range(16)],
        eval_cpus=[list(range(64 + i * 4, 68 + i * 4)) for i in range(8)],
        other_controllers=[str(r.resolve()) for r in OTHER_ROOTS],
        limitations=['Reused joint-training baselines are separate runs; equality of configuration does not guarantee identical floating-point Flow trajectories.',
                    'Two training seeds provide an initial comparison; no evaluation-based choice of pretrain duration.'])
    atomic(path, plan)
    (root / 'EXPERIMENT_KO.txt').write_text(
        'FEQ Flow 사전학습 ablation: default10, seed0/1, gamma0.995\n\n'
        '사전학습군: BC Flow만1M회 학습한 후 고정하고 Q 및 MDN actor를 초기 상태에서1M회 학습한다.\n'
        '공동학습 기준군도 Flow와 Q/MDN 각각1M회 업데이트한 기존20개 결과를 재사용한다.\n'
        '모든 환경4층512, batch256, Adam3e-4, tau0.9, targetEMA0.005, N9.\n'
        'AntMaze target head=min, 나머지mean; 보상 범위 target clipping 유지.\n'
        '사전학습 중 Q/MDN 업데이트0; Q학습 중 Flow 업데이트0. 전환 시 optimizer와 난수는 초기 상태로 시작한다.\n'
        '매1000 Q step마다 Flow 파라미터 최대 변화0을 검증하고 최종 해시도 비교한다.\n'
        '평가: Q학습800K/900K/1M, Lean9 및 MDN actor 각각50episode, reset seed42~91.\n'
        '두 시드의 평균과 sample SD를 보고하며 최상 checkpoint를 선택하지 않는다.\n'
        'GPU0/1 각8슬롯. 기존 A/B 작업의 사용 슬롯은 비워두고 완료 시 채운다.\n'
        '로그/모델/분석은 이 디렉터리 아래에 저장한다.\n')
    print(json.dumps(dict(new_runs=len(jobs), reused_joint_baselines=len(baseline))))


def analyze(root):
    plan = json.loads((root / 'registration.json').read_text())
    rows = []
    for item in plan['baseline']:
        for mode in ('lean', 'actor'):
            records = sorted((r for r in item['evaluations'] if r['mode'] == mode), key=lambda r: r['step'])
            assert len(records) == 3
            rows.append(dict(method='joint', code=item['code'], seed=item['seed'], deployment=mode,
                points=3, last3_success_pct=statistics.mean(r['success_pct'] for r in records)))
    for job in plan['jobs']:
        for mode in ('lean', 'actor'):
            values = []
            for step in STEPS:
                path = Path(job['evaluation_directory']) / f'{step}_{mode}.json'
                if not path.exists():
                    continue
                record = json.loads(path.read_text())
                assert record['environment'] == job['environment'] and record['training_seed'] == job['seed']
                assert record['step'] == step and record['policy_mode'] == mode and record['n_episodes'] == 50
                assert record['config_sha256'] == sha(Path(job['output']) / 'config.json')
                values.append(100 * record['success_rate'])
            rows.append(dict(method='pretrained', code=job['code'], seed=job['seed'], deployment=mode,
                points=len(values), last3_success_pct=statistics.mean(values) if len(values) == 3 else ''))
    summary = []
    for code, env in FAMILIES:
        for mode in ('lean', 'actor'):
            for method in ('joint', 'pretrained'):
                group = sorted((r for r in rows if r['method'] == method and r['code'] == code
                    and r['deployment'] == mode and r['points'] == 3), key=lambda r: r['seed'])
                if len(group) != 2:
                    continue
                values = [r['last3_success_pct'] for r in group]
                summary.append(dict(code=code, environment=env, deployment=mode, method=method,
                    mean_success_pct=statistics.mean(values), sample_sd_pct=statistics.stdev(values),
                    seed0_success_pct=values[0], seed1_success_pct=values[1]))
    folder = root / 'analysis'
    folder.mkdir(exist_ok=True)
    write_csv(folder / 'per_seed_results.csv', rows)
    if summary:
        write_csv(folder / 'task_mean_sd.csv', summary)
    complete = len(summary) == 40 and all((Path(j['output']) / 'completed.json').exists() for j in plan['jobs'])
    atomic(folder / 'summary.json', dict(complete=complete, complete_cells=len(summary), expected_cells=40, time=time.time()))
    if complete:
        lines = ['FEQ Flow 사전학습 비교: gamma0.995, default10, seed0/1, width512',
                 '수치: 각 시드800K/900K/1M 평균 후 두 시드 평균 +/- sample SD.', '']
        for mode in ('lean', 'actor'):
            lines.append(mode + ' | 공동학습 | Flow 사전학습 후 고정')
            for code, _ in FAMILIES:
                cells = [next(r for r in summary if r['code'] == code and r['deployment'] == mode and r['method'] == method)
                         for method in ('joint', 'pretrained')]
                lines.append(code + ' | ' + ' | '.join(f"{r['mean_success_pct']:.2f} +/- {r['sample_sd_pct']:.2f}" for r in cells))
            for method in ('joint', 'pretrained'):
                lines.append(f"macro {method}: {statistics.mean(r['mean_success_pct'] for r in summary if r['deployment'] == mode and r['method'] == method):.2f}")
        (folder / 'RESULTS_KO.txt').write_text('\n'.join(lines) + '\n')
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
            if not stopping[0]:
                pending = [j for j in plan['jobs'] if not (Path(j['output']) / 'completed.json').exists()
                    and 'train:' + j['id'] not in workers and 'train:' + j['id'] not in failures]
                pending.sort(key=lambda j: (j['seed'], j['code']))
                used = {w['slot'] for w in [*workers.values(), *external] if w['kind'] == 'train'}
                for slot, (gpu, _) in enumerate(plan['train_slots']):
                    if slot in used or not pending:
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
                    token, job, step, mode, output = pending.pop(0)
                    spawn(token, ['-m', EVAL, '--run', job['output'], '--step', str(step), '--mode', mode,
                                 '--output', str(output)], cpus, None, output, output.with_suffix('.log'), 'eval', slot)
            complete = train_done == len(plan['jobs']) and eval_done == 6 * len(plan['jobs']) and not workers
            phase = 'complete' if complete else 'stopping' if stopping[0] else 'failed' if failures and not workers else 'running'
            atomic(statuspath, dict(phase=phase, pid=os.getpid(), birth=birth(os.getpid()), workers=workers,
                attempts=attempts, failures=failures, training_complete=train_done, expected_training=len(plan['jobs']),
                flow_pretraining_complete=sum((Path(j['output']) / 'pretrain_completed.json').exists() for j in plan['jobs']),
                evaluations_complete=eval_done, expected_evaluations=6 * len(plan['jobs']),
                active_training=sum(w['kind'] == 'train' for w in workers.values()),
                active_evaluation=sum(w['kind'] == 'eval' for w in workers.values()),
                external_active_training=sum(w['kind'] == 'train' for w in external), time=time.time()))
            if complete:
                assert analyze(root)
            if phase in ('complete', 'failed') or (stopping[0] and not workers):
                return
            time.sleep(5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('register', 'run', 'supervise', 'analyze'))
    parser.add_argument('--root', type=Path, default=ROOT)
    args = parser.parse_args()
    if args.action == 'supervise':
        shared.SELF = SELF
        shared.supervise(args.root.resolve())
    else:
        {'register': register, 'run': run, 'analyze': analyze}[args.action](args.root.resolve())


if __name__ == '__main__':
    main()
