"""Score mean, expectile, second-largest and max on identical held-out action banks."""
import argparse
from math import comb
from pathlib import Path

import numpy as np

from ..flow_iql_research.default_gamma_pair_n9_v1 import atomic, sha, write_csv


def compare(path):
    with np.load(path) as data:
        scores = data['residual_score_bank'].astype(np.float64)
        reference = data['reference_4096']
        reference_check = data['reference_check']
        learned = data['v']
    assert scores.shape == (256, 2048)
    n, tau = 9, .9
    groups = scores.shape[1] // n
    bank = scores[:, :groups*n].reshape(len(scores), groups, n)
    ordered = np.sort(bank, axis=-1)
    # For an upper expectile the maximizing tilt puts higher weights on
    # values above the root. Enumerate each possible sorted split.
    prefix = np.concatenate([np.zeros_like(ordered[..., :1]), np.cumsum(ordered, axis=-1)], axis=-1)
    k = np.arange(n + 1)
    weighted = ((1-tau)*prefix + tau*(prefix[..., -1:] - prefix)) / ((1-tau)*k + tau*(n-k))
    root = weighted.max(axis=-1)
    diff = bank - root[..., None]
    np.testing.assert_allclose(np.mean(np.where(diff >= 0, tau, 1-tau)*diff, axis=-1), 0, atol=1e-10)
    second, maximum, mean = ordered[..., -2], ordered[..., -1], bank.mean(-1)
    expected = root.mean(axis=1)

    def rms(x):
        return float(np.sqrt(np.mean(np.square(x))))

    return dict(states=len(bank), banks_per_state=groups, N=n, raw_source=str(path), source_sha256=sha(path),
                max_minus_root=float((maximum-root).mean()), second_minus_root=float((second-root).mean()),
                root_minus_mean=float((root-mean).mean()), fraction_root_over_second=float((root > second).mean()),
                root_minus_pop=float((expected-reference).mean()), root_pop_rms=rms(expected-reference),
                pop_reference_repeat_rms=rms(reference-reference_check), root_bank_sd_rms=rms(root.std(axis=1,ddof=1)),
                root_monte_carlo_se_rms=rms(root.std(axis=1,ddof=1))/np.sqrt(groups),
                B_minus_pop_rms=rms(learned-reference), B_minus_finite_mean_rms=rms(learned-expected))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('artifacts', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    rows = []
    for g, base in ((.995, args.artifacts / 'g995'), (.999, args.artifacts)):
        for task in ('cube2', 'puzzle4', 'hmm', 'scene'):
            for seed in (0, 1):
                bank = base / 'fixed_teacher' / f'{task}_s{seed}' / 'calibration' / 'states.npz'
                rows.append(dict(gamma=g, code=task, seed=seed, **compare(bank)))
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / 'matched_candidate_operators_B800k.csv', rows)
    probabilities = {}
    for n in (1, 3, 9, 32):
        probabilities[n] = sum(comb(n, k)*.1**k*.9**(n-k)*(.9*k)/(.9*k+.1*(n-k)) for k in range(n+1))
    atomic(args.output / 'operator_check.json', dict(binary_population=.5, binary_expected_sample_expectile=probabilities,
        total_checkpoint_cells=len(rows), all_max_above_finite=all(r['max_minus_root']>0 for r in rows),
        negative_mean_finite_minus_reference=sum(r['root_minus_pop']<0 for r in rows),
        larger_B_fit_than_finite_shift=sum(r['B_minus_pop_rms']>r['root_pop_rms'] for r in rows),
        source_sha256=sha(__file__)))


if __name__ == '__main__':
    main()
