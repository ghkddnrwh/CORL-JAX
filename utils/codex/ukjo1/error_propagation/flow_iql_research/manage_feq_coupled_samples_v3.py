"""Extend the frozen coupled-N queue with gamma=.995, seeds 2/3 only.

Training/evaluation still use v2. The existing controller's workers are adopted
unchanged; one controller retains ownership of all 16 GPU and eight CPU slots.
"""
import argparse
from collections import defaultdict
import copy
import json
from pathlib import Path
import shutil
import statistics
import time

from utils.codex.ukjo1.error_propagation.flow_iql_research import manage_feq_coupled_samples_v2 as frozen
from utils.codex.ukjo1.error_propagation.flow_iql_research.default_gamma_pair_n9_v1 import FAMILIES, PREFIX, STEPS, atomic, sha, write_csv

ROOT = frozen.ROOT
EXTENSION = ROOT.parent / 'feq_coupled_n6_n12_k_equals_n_default10_g995_seed23_20261210_v1'
SELF = PREFIX + 'manage_feq_coupled_samples_v3'


def stage(root, extension):
    """Build and validate a proposed plan without changing the live queue."""
    from utils.codex.ukjo1.error_propagation.flow_iql_research import feq_coupled_samples_core_v2 as core
    original = json.loads((root / 'registration.json').read_text())
    assert len(original['jobs']) == 80, 'Extension is already installed or base plan differs'
    assert not (root / 'STOP').exists()
    for path, digest in {**original['source_sha256'], **original['scheduler_source_sha256']}.items():
        assert sha(path) == digest, path
    extension.mkdir(parents=True, exist_ok=True)
    artifacts = Path('/data/sda2/ukjo1/codex/error_propagation') / extension.relative_to(Path.cwd())
    artifacts.mkdir(parents=True, exist_ok=True)
    assert shutil.disk_usage(artifacts).free > 40 * 1024**3
    jobs = []
    for code, environment in FAMILIES:
        for n in (6, 12):
            for seed in (2, 3):
                name = f'g995_n{n}_{code}_s{seed}'
                cfg = core.config_for(environment, f'g995_n{n}')
                spec = cfg['onestep_specification']
                assert cfg['discount'] == .995
                assert cfg['backup_samples'] == cfg['num_samples'] == spec['actor_label_samples'] == spec['deployment_flow_samples'] == spec['mixture_components'] == n
                previous = next(j for j in original['jobs'] if j['environment'] == environment and j['gamma'] == .995 and j['n'] == n and j['seed'] == 0)
                saved = json.loads((Path(previous['output']) / 'config.json').read_text())['identity']
                assert json.loads(json.dumps(cfg)) == saved['config']
                assert saved['steps'] == 1000000
                output = artifacts / 'runs' / name
                assert not (output / 'config.json').exists(), output
                jobs.append(dict(id=name, method=f'coupled_n{n}', recipe=f'g995_n{n}', code=code,
                    environment=environment, gamma=.995, n=n, seed=seed, bootstrap_samples=n,
                    actor_label_samples=n, deployment_flow_samples=n, MDN_components=n,
                    output=str(output), evaluation_directory=str(extension / 'evaluations' / name)))
    assert len(jobs) == 40
    assert not ({j['id'] for j in jobs} & {j['id'] for j in original['jobs']})

    # Read existing N9/K9 seed2/3 results; do not queue reference training.
    reference_root = root.parent / 'feq_width512_default10_g995_g999_seed23_20261128_v1'
    reference_plan = json.loads((reference_root / 'registration.json').read_text())
    assert json.loads((reference_root / 'analysis/summary.json').read_text())['complete']
    references = []
    ignored = {'name', 'discount', 'candidate_count_rule', 'backup_samples', 'actor_label_samples',
               'deployment_flow_samples', 'reference_target_recipe', 'giant_search'}
    for old in reference_plan['jobs'] + reference_plan['reused_width512']:
        if old['gamma'] != .995:
            continue
        output = Path(old['output'])
        identity = json.loads((output / 'config.json').read_text())['identity']
        cfg = identity['config']
        expected = json.loads(json.dumps(core.config_for(identity['environment'], 'g995_n9')))
        actual = copy.deepcopy(cfg)
        actual_spec, expected_spec = actual.pop('onestep_specification'), expected.pop('onestep_specification')
        assert actual == expected, old['id']
        assert {k: v for k, v in actual_spec.items() if k not in ignored} == {k: v for k, v in expected_spec.items() if k not in ignored}, old['id']
        assert identity['seed'] in (2, 3) and cfg['discount'] == .995
        assert cfg['backup_samples'] == cfg['num_samples'] == actual_spec['mixture_components'] == 9
        assert json.loads((output / 'completed.json').read_text())['step'] == 1000000
        if 'evaluation_directory' in old:
            evaluations = [dict(mode=m, step=t, path=str(Path(old['evaluation_directory']) / f'{t}_{m}.json')) for m in ('lean', 'actor') for t in STEPS]
        else:
            evaluations = copy.deepcopy(old['evaluations'])
        for record in evaluations:
            value = json.loads(Path(record['path']).read_text())
            assert value['training_seed'] == identity['seed'] and value['n_episodes'] == 50
            assert value['config_sha256'] == sha(output / 'config.json')
            assert value['step'] == record['step'] and value['policy_mode'] == record['mode']
            record['sha256'] = sha(record['path'])
        assert len(evaluations) == 6
        references.append(dict(code=old['code'], environment=identity['environment'], gamma=.995,
            seed=identity['seed'], n=9, output=str(output), config_sha256=sha(output / 'config.json'), evaluations=evaluations))
    assert len(references) == 20
    plan = copy.deepcopy(original)
    plan['jobs'].extend(jobs)
    plan['reference_n9'].extend(references)
    plan.update(seeds=[0, 1, 2, 3], seeds_by_gamma={'0.995': [0, 1, 2, 3], '0.999': [0, 1]},
        expected_training=120, expected_evaluations=720, updated=time.time(),
        aggregation='800K/900K/1M mean per seed, then mean and sample SD across the registered seeds for each gamma',
        extension_registration=str(extension / 'registration.json'))
    plan['scheduler_source_sha256'].update({str(Path(__file__).resolve()): sha(__file__),
        str(Path(frozen.shared.__file__).resolve()): sha(frozen.shared.__file__)})
    plan['notes'].append('2026-12-10: added only gamma=.995 N6/12 seeds2/3 (40 jobs); current seeds0/1 keep priority. Existing N9 seeds2/3 reused.')
    expected = {(env, gamma, n, seed) for _, env in FAMILIES for gamma in (.995, .999)
                for n in (6, 12) for seed in plan['seeds_by_gamma'][str(gamma)]}
    assert len(plan['jobs']) == len(expected) == 120
    assert {(j['environment'], j['gamma'], j['n'], j['seed']) for j in plan['jobs']} == expected
    assert len({j['output'] for j in plan['jobs']}) == 120
    assert len({(r['environment'], r['gamma'], r['seed']) for r in plan['reference_n9']}) == 60
    atomic(extension / 'proposed_parent_registration.json', plan)
    atomic(extension / 'registration.json', dict(study='Coupled FEQ gamma.995 seed2/3 extension', created=time.time(),
        parent_root=str(root), parent_registration_sha256=sha(root / 'registration.json'),
        gamma=[.995], seeds=[2, 3], sample_counts=[6, 12], MDN_components='equals_N',
        jobs=jobs, reference_n9=references, expected_training=40, expected_evaluations=240,
        source_sha256=plan['source_sha256'], scheduler_source_sha256=plan['scheduler_source_sha256'],
        scheduler='Parent v3 controller owns all slots; do not start a second controller here.',
        artifact_root=str(artifacts), phase='staged'))
    (extension / 'source').mkdir(exist_ok=True)
    for source in [__file__, frozen.__file__]:
        shutil.copyfile(source, extension / 'source' / Path(source).name)
    atomic(extension / 'validation.json', dict(status='pass', time=time.time(), new_jobs=40,
        unchanged_operative_configs=40, reference_N9_configs_verified=20, existing_source_hashes_unchanged=True,
        new_gamma0999_jobs=0, duplicate_ids=0, training_and_evaluation_modules='unchanged v2'))
    print(json.dumps(dict(staged_jobs=40, proposed_total=120, reused_reference_runs=20)))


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
                  for code, _ in FAMILIES for n in (6, 9, 12) for mode in ('lean', 'actor'))]
        if not paired:
            continue
        for n in (6, 9, 12):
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
    evals = sum(r['points'] for r in rows if r['origin'] == 'new')
    expected = 6 * len(plan['jobs'])
    complete = evals == expected and all((Path(j['output']) / 'completed.json').exists() for j in plan['jobs']) and all(r['complete'] for r in summary)
    atomic(folder / 'summary.json', dict(complete=complete, new_evaluations=evals, expected_new_evaluations=expected,
        complete_cells=sum(r['complete'] for r in summary), available_cells=len(summary), expected_cells=120,
        reference_n9_runs=len(plan['reference_n9']), seeds_by_gamma=plan['seeds_by_gamma'], time=time.time()))
    if complete:
        lines = ['FEQ N=K6/9/12: gamma.995 seeds0-3; gamma.999 seeds0/1; 512x4.',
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
                    selected = [next(r for r in summary if r['code'] == code and r['gamma'] == gamma and r['deployment'] == mode and r['n'] == n) for n in (6, 9, 12)]
                    ax.errorbar([6, 9, 12], [r['mean'] for r in selected], yerr=[r['sample_sd'] for r in selected], marker='o', capsize=3)
                    for i, seed in enumerate(plan['seeds_by_gamma'][str(gamma)]):
                        shift = .08 * (i - (len(plan['seeds_by_gamma'][str(gamma)]) - 1) / 2)
                        ax.scatter([6 + shift, 9 + shift, 12 + shift], [r[f'seed{seed}'] for r in selected], s=12, c='black')
                    ax.set_title(code)
                    ax.set_xticks([6, 9, 12])
                    ax.set_ylim(0, 105)
                    ax.grid(alpha=.2)
                fig.suptitle(f'Coupled N=K, gamma={gamma}, {mode}, seeds={plan["seeds_by_gamma"][str(gamma)]}')
                fig.tight_layout()
                fig.savefig(folder / f'success_g{gamma}_{mode}.png', dpi=180)
                plt.close(fig)
    return complete


def run(root):
    frozen.analyze = analyze
    frozen.run(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('stage', 'run', 'supervise', 'analyze'))
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--extension', type=Path, default=EXTENSION)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.action == 'stage':
        stage(root, args.extension.resolve())
    elif args.action == 'supervise':
        frozen.shared.SELF = SELF
        frozen.shared.supervise(root)
    else:
        {'run': run, 'analyze': analyze}[args.action](root)


if __name__ == '__main__':
    main()
