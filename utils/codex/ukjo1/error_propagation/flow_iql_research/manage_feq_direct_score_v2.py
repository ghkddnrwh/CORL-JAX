"""Continue direct-score experiments after removing duplicate B runs.

Training sources stay frozen for checkpoint compatibility. The queue and
reports use only the active jobs in registration.json. Earlier B results are
referenced at their original location rather than copied or retrained here.
"""
import argparse
import json
from pathlib import Path
import statistics
import time

from utils.codex.ukjo1.error_propagation.flow_iql_research import manage_feq_direct_score_v1 as frozen

SELF = frozen.PREFIX + 'manage_feq_direct_score_v2'


def analyze(root):
    plan = json.loads((root / 'registration.json').read_text())
    assert all(job['method'] != 'B' for job in plan['jobs'])
    rows = []
    for job in plan['jobs']:
        for mode in ('lean', 'actor'):
            scores = []
            for step in frozen.STEPS:
                path = Path(job['evaluation_directory']) / f'{step}_{mode}.json'
                if not path.exists():
                    continue
                record = json.loads(path.read_text())
                assert record['environment'] == job['environment']
                assert record['training_seed'] == job['seed']
                assert record['step'] == step and record['policy_mode'] == mode
                assert record['n_episodes'] == plan['episodes']
                assert record['config_sha256'] == frozen.sha(Path(job['output']) / 'config.json')
                scores.append(100 * record['success_rate'])
            rows.append(dict(method=job['method'], code=job['code'], seed=job['seed'],
                deployment=mode, points=len(scores),
                mean_success_pct=statistics.mean(scores) if len(scores) == len(frozen.STEPS) else ''))
    summary = []
    pairs = list(dict.fromkeys((j['code'], j['method']) for j in plan['jobs']))
    for code, method in pairs:
        seeds = sorted(j['seed'] for j in plan['jobs'] if j['code'] == code and j['method'] == method)
        for mode in ('lean', 'actor'):
            selected = sorted((r for r in rows if r['code'] == code and r['method'] == method
                and r['deployment'] == mode and r['points'] == len(frozen.STEPS)), key=lambda r: r['seed'])
            if [r['seed'] for r in selected] != seeds:
                continue
            vals = [r['mean_success_pct'] for r in selected]
            summary.append(dict(code=code, method=method, deployment=mode, mean=statistics.mean(vals),
                sample_sd=statistics.stdev(vals) if len(vals) > 1 else 0.,
                **{f'seed{r["seed"]}': r['mean_success_pct'] for r in selected}))
    audits = []
    for code, seed in dict.fromkeys((j['code'], j['seed']) for j in plan['jobs']):
        selected = [j for j in plan['jobs'] if j['code'] == code and j['seed'] == seed]
        for step in range(100000, plan['steps'] + 1, 100000):
            hashes = {}
            for job in selected:
                path = Path(job['output']) / f'parameter_hashes_{step}.json'
                if path.exists():
                    hashes[job['method']] = json.loads(path.read_text())['hashes']['modules_actor_flow']
            if len(hashes) > 1:
                audits.append(dict(code=code, seed=seed, step=step, hashes=hashes,
                                   all_equal=len(set(hashes.values())) == 1))
    folder = root / 'analysis'
    folder.mkdir(exist_ok=True)
    frozen.write_csv(folder / 'per_seed_results.csv', rows)
    if summary:
        frozen.write_csv(folder / 'task_mean_sd.csv', summary)
    frozen.atomic(folder / 'flow_identity.json', audits)
    expected_cells = 2 * len(pairs)
    complete = len(summary) == expected_cells and all(
        (Path(j['output']) / 'completed.json').exists() for j in plan['jobs'])
    frozen.atomic(folder / 'summary.json', dict(complete=complete, complete_cells=len(summary),
        expected_cells=expected_cells, active_methods=list(plan['methods']),
        flow_identity_all_observed_equal=all(a['all_equal'] for a in audits) if audits else None,
        reference_results=plan.get('reference_results', {}), time=time.time()))
    if complete:
        lines = ['FEQ direct-score controls: gamma.999, seed0/1, 512x4; 800K/900K/1M each50episodes.',
                 'Active methods: FEQ, SCORE9, FEQ-clip9. Earlier B reference remains at its original path.',
                 'method | task | deployment | mean +/- sample SD']
        lines += [f"{r['method']} | {r['code']} | {r['deployment']} | {r['mean']:.2f} +/- {r['sample_sd']:.2f}"
                  for r in summary]
        (folder / 'RESULTS_KO.txt').write_text('\n'.join(lines) + '\n')
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import numpy as np
        methods = tuple(plan['methods'])
        codes = list(dict.fromkeys(j['code'] for j in plan['jobs']))
        for mode in ('lean', 'actor'):
            fig, axes = plt.subplots(1, len(codes), figsize=(13, 3.7), sharey=True)
            for ax, code in zip(np.atleast_1d(axes), codes):
                selected = [next(r for r in summary if r['code'] == code and r['method'] == m
                    and r['deployment'] == mode) for m in methods]
                positions = np.arange(len(methods))
                ax.bar(positions, [r['mean'] for r in selected],
                    yerr=[r['sample_sd'] for r in selected], capsize=3,
                    color=['#0072b2', '#009e73', '#999999'])
                for i, r in enumerate(selected):
                    for offset, seed in zip((-.08, .08), plan['seeds']):
                        ax.scatter(i + offset, r[f'seed{seed}'], c='black', s=14, zorder=3)
                ax.set_xticks(positions, methods, rotation=35, ha='right')
                ax.set_title(code)
                ax.set_ylim(0, 105)
                ax.grid(axis='y', alpha=.2)
            np.atleast_1d(axes)[0].set_ylabel('Success (%)')
            fig.suptitle(f'{mode}: 800K/900K/1M mean per seed; dots=seeds0/1, bars=mean +/- sample SD')
            fig.tight_layout()
            fig.savefig(folder / f'success_{mode}.png', dpi=180)
            plt.close(fig)
    return complete


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('run', 'supervise', 'analyze'))
    parser.add_argument('--root', type=Path, default=frozen.ROOT)
    args = parser.parse_args()
    root = args.root.resolve()
    plan = json.loads((root / 'registration.json').read_text())
    assert 'B' not in plan['methods'] and all(j['method'] != 'B' for j in plan['jobs'])
    for path, expected in plan['scheduler_source_sha256'].items():
        assert frozen.sha(path) == expected, path
    frozen.shared.SELF = SELF
    frozen.analyze = analyze
    if args.action == 'supervise':
        frozen.shared.supervise(root)
    elif args.action == 'run':
        frozen.run(root)
    else:
        analyze(root)


if __name__ == '__main__':
    main()
