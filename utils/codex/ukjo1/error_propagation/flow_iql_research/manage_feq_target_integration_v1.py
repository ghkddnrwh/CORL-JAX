"""Run matched-query FEQ improvements and compare both late deployment scores."""
import argparse
import json
from pathlib import Path
import statistics
import time

from utils.codex.ukjo1.error_propagation.flow_iql_research import manage_feq_flow_pretrain_v1 as engine
from utils.codex.ukjo1.error_propagation.flow_iql_research.default_gamma_pair_n9_v1 import PREFIX, STEPS, atomic, sha, write_csv

from utils.codex.ukjo1.error_propagation.flow_iql_research.log_paths import DIAGNOSIS_ROOT

ROOT = DIAGNOSIS_ROOT / 'feq_target_integration_g0999_seed01_20261203_v1'
PARENT = DIAGNOSIS_ROOT / 'feq_learned_v_target_ablation_g0999_seed01_20261129_v1'
CODES = ('cube2', 'puzzle4', 'hmm', 'scene')
SELF = PREFIX + 'manage_feq_target_integration_v1'


def register(root):
    from utils.codex.ukjo1.error_propagation.flow_iql_research import feq_target_integration_core_v1 as core
    root.mkdir(parents=True, exist_ok=True)
    if (root / 'registration.json').exists():
        print('Already registered')
        return
    prior = json.loads((PARENT / 'registration.json').read_text())
    baselines, jobs = [], []
    for code in CODES:
        for seed in (0, 1):
            old = next(r for r in prior['baseline'] if r['code'] == code and r['seed'] == seed)
            baseline = dict(old, method='FEQ')
            assert sha(Path(old['run']) / 'config.json') == old['config_sha256']
            baselines.append(baseline)
            oldb = next(r for r in prior['jobs'] if r['code'] == code and r['seed'] == seed and r['method'] == 'B')
            evaluations = []
            for mode in ('lean', 'actor'):
                for step in STEPS:
                    path = Path(oldb['evaluation_directory']) / f'{step}_{mode}.json'
                    record = json.loads(path.read_text())
                    evaluations.append(dict(mode=mode, step=step, path=str(path), sha256=sha(path), success_pct=100 * record['success_rate']))
            baselines.append(dict(method='B', code=code, seed=seed, environment=oldb['environment'],
                run=oldb['output'], config_sha256=sha(Path(oldb['output']) / 'config.json'), evaluations=evaluations))
            for recipe in core.RECIPES:
                method = 'pooled36' if recipe.endswith('pooled36') else 'avg4x9'
                name = f'{method}_{code}_s{seed}'
                jobs.append(dict(id=name, method=method, code=code, environment=old['environment'],
                    seed=seed, gamma=.999, recipe=recipe, output=str(root / 'runs' / name),
                    evaluation_directory=str(root / 'evaluations' / name)))
    sources = {str(p): sha(p) for p in core.source_paths()}
    folder = root / 'source'
    folder.mkdir(exist_ok=True)
    for name in sources:
        p = Path(name)
        (folder / ('vendor_' + p.name if p.parent.name == 'vendor' else p.name)).write_bytes(p.read_bytes())
    atomic(root / 'registration.json', dict(study='FEQ equal36-query target estimation controls',
        motivation='FEQ versus B has bitwise equal BC Flow in all12 target-task checkpoint comparisons; frozen MC shows N9 target sampling noise and downward mean shifts.',
        primary_tasks=['cube2', 'puzzle4'], generalization_controls=['hmm', 'scene'],
        gamma=.999, seeds=[0, 1], width=512, layers=4, expectile=.9, training_steps=1000000,
        target_queries_per_update=36, deployment_actions=9, actor_label_actions=9, V_updates=0,
        methods={'FEQ': 'reused N9 reference', 'B': 'reused Flow9 learned V reference',
                 'pooled36': 'one sample expectile over36 independent actions',
                 'avg4x9': 'mean of four independent nine-action sample expectiles'},
        comparison='Both new methods use36 queries; FEQ N9 uses9, so comparisons to FEQ are not equal compute.',
        evaluation_steps=STEPS, episodes=50, first_episode_seed=42,
        checkpoint_retention='Retain latest and800K/900K/1M only; no100K/300K checkpoints.',
        jobs=jobs, baseline=baselines, source_sha256=sources,
        train_slots=[[gpu, local] for local in range(8) for gpu in (0, 1)],
        train_cpus=[list(range(i * 4, i * 4 + 4)) for i in range(16)],
        eval_cpus=[list(range(64 + i * 4, 68 + i * 4)) for i in range(8)],
        other_controllers=[str(engine.PRIOR.resolve()), str(engine.shared.OTHER.resolve())],
        created=time.time()))
    (root / 'EXPERIMENT_KO.txt').write_text(
        'FEQ target 추정 개선 대조: gamma0.999, width512, seed0/1\n\n'
        '주 대상: Cube Double, Puzzle4x4. 성능 유지 확인: HM-M, Scene. 신규16개 학습.\n'
        'Pooled36: Flow 행동36개의 Q로 하나의 sample expectile을 계산한다.\n'
        'Avg4x9: 독립적인9개 행동의 expectile4개를 평균한다.\n'
        '두 신규 방법은 target 행동 조회 수36개로 같다. 기존 FEQ9보다 target 조회 비용은4배다.\n'
        'Avg4x9는9표본 expectile의 평균적 편향을 유지하면서 분산을 낮추는 대조이고,\n'
        'Pooled36는 표본 수 증가에 따른 편향/분산 감소를 함께 확인한다.\n'
        'Flow 공동학습, MDN best9 학습, 배포 후보9개, target EMA.005, clipping은 유지한다.\n'
        '별도 V 회귀는 없다. 1M학습;800K/900K/1M각50episode평가;두 시드 평균+SD.\n'
        '진단과 훈련 성능은 구분한다. 진단상의 MC 오차 감소가 성공률 개선을 보장하지 않는다.\n')
    print(json.dumps(dict(new_runs=len(jobs), reused_baselines=len(baselines))))


def analyze(root):
    plan = json.loads((root / 'registration.json').read_text())
    rows = []
    for b in plan['baseline']:
        for mode in ('lean', 'actor'):
            records = [r for r in b['evaluations'] if r['mode'] == mode]
            rows.append(dict(method=b['method'], code=b['code'], seed=b['seed'], deployment=mode,
                points=3, last3_success_pct=statistics.mean(r['success_pct'] for r in records)))
    for job in plan['jobs']:
        for mode in ('lean', 'actor'):
            values = []
            for step in STEPS:
                path = Path(job['evaluation_directory']) / f'{step}_{mode}.json'
                if not path.exists():
                    continue
                e = json.loads(path.read_text())
                assert e['environment'] == job['environment'] and e['training_seed'] == job['seed']
                assert e['step'] == step and e['policy_mode'] == mode and e['n_episodes'] == 50
                assert e['config_sha256'] == sha(Path(job['output']) / 'config.json')
                values.append(100 * e['success_rate'])
            rows.append(dict(method=job['method'], code=job['code'], seed=job['seed'], deployment=mode,
                points=len(values), last3_success_pct=statistics.mean(values) if len(values) == 3 else ''))
    summary = []
    for code in CODES:
        for mode in ('lean', 'actor'):
            for method in ('FEQ', 'B', 'pooled36', 'avg4x9'):
                group = sorted((r for r in rows if r['code'] == code and r['deployment'] == mode
                    and r['method'] == method and r['points'] == 3), key=lambda r: r['seed'])
                if len(group) != 2:
                    continue
                values = [r['last3_success_pct'] for r in group]
                summary.append(dict(code=code, deployment=mode, method=method,
                    mean_success_pct=statistics.mean(values), sample_sd_pct=statistics.stdev(values),
                    seed0_success_pct=values[0], seed1_success_pct=values[1]))
    folder = root / 'analysis'
    folder.mkdir(exist_ok=True)
    write_csv(folder / 'per_seed_results.csv', rows)
    write_csv(folder / 'task_mean_sd.csv', summary)
    complete = len(summary) == 32 and all((Path(j['output']) / 'completed.json').exists() for j in plan['jobs'])
    atomic(folder / 'summary.json', dict(complete=complete, complete_cells=len(summary), expected_cells=32, time=time.time()))
    if complete:
        lines = ['FEQ target 추정 개선 대조, gamma0.999, seed0/1, width512',
            '각 시드800K/900K/1M 평균; 두 시드 평균 +/- sample SD. 신규 방법은 target36조회.', '']
        for mode in ('lean', 'actor'):
            lines.append(mode + ' | FEQ9 | B | Pooled36 | Avg4x9')
            for code in CODES:
                values = [next(r for r in summary if r['code'] == code and r['deployment'] == mode and r['method'] == m)
                          for m in ('FEQ', 'B', 'pooled36', 'avg4x9')]
                lines.append(code + ' | ' + ' | '.join(f"{v['mean_success_pct']:.2f} +/- {v['sample_sd_pct']:.2f}" for v in values))
        (folder / 'RESULTS_KO.txt').write_text('\n'.join(lines) + '\n')
    return complete


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('register', 'run', 'supervise', 'analyze'))
    parser.add_argument('--root', type=Path, default=ROOT)
    args = parser.parse_args()
    engine.TRAIN = PREFIX + 'train_feq_target_integration_v1'
    engine.EVAL = PREFIX + 'evaluate_feq_target_integration_v1'
    engine.SELF = SELF
    engine.shared.SELF = SELF
    engine.analyze = analyze
    if args.action == 'register':
        register(args.root.resolve())
    elif args.action == 'analyze':
        analyze(args.root.resolve())
    elif args.action == 'run':
        engine.run(args.root.resolve())
    else:
        engine.shared.supervise(args.root.resolve())
