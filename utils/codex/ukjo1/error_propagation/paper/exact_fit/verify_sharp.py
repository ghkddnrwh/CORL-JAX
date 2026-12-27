"""Independent finite-state check for the sharp FEQ stability theorem.

Use full Q-tables, a state-action transition tensor and all 256 core sign
patterns of the constrained expectile fit. No scalar iteration is used to
generate learning curves. Everything is deterministic in double precision.
"""
import argparse
import csv
import itertools
import json
from math import comb
from pathlib import Path

import numpy as np


def weights(q, beta, tau, n=None):
    """Conditional weights for two actions, with optional exact bank averaging."""
    p = np.where(q[:, 1] > q[:, 0], beta[:, 1], beta[:, 0])

    def high(x):
        return tau*x / (tau*x + (1-tau)*(1-x))

    if n is None:
        a = high(p)
    else:
        a = sum(comb(n, j)*p**j*(1-p)**(n-j)*high(j/n) for j in range(n+1))
    right = np.where(q[:, 1] > q[:, 0], a, 1-a)
    return np.stack([1-right, right], axis=1)


def as_matrix(w):
    return (np.eye(len(w))[:, :, None]*w[None, :, :]).reshape(len(w), -1)


class Problem:
    """Order o, (1,+), (1,-), (2,+), (2,-). Root actions are (-,+)."""

    def __init__(self, gamma, tau=.9, rho=.1, rare=.1, R=2., delta=.05, n=9):
        self.gamma, self.tau, self.rho, self.R, self.delta = gamma, tau, rho, R, delta
        self.n = n
        self.d = gamma*(1-rho)
        self.P = np.zeros((5, 2, 5))
        self.P[0, 0, [2, 4]] = self.P[0, 1, [1, 3]] = .5
        self.P[1:, :, 0] = rho
        for i, j in enumerate([3, 4, 1, 2], 1):
            self.P[i, :, j] = 1-rho
        self.r = np.array([[delta, 0]] + [[0., 1.]]*4)
        self.beta = np.array([[.5, .5]] + [[rare, 1-rare]]*2 + [[1-rare, rare]]*2)
        self.nu = np.array([rho, .25, .25, .25, .25])/(1+rho)
        np.testing.assert_allclose(np.einsum('i,ia,iaj->j', self.nu, self.beta, self.P), self.nu)
        assert np.min(self.beta) > 0
        self.X = np.array([[1, 0, 1], [1, 0, -1], [0, 1, R], [0, 1, -R]], float)
        self.L = self.X @ np.linalg.solve(self.X.T @ self.X, self.X.T)
        # Replicate each state design row once for each of its two actions.
        X = self.X.repeat(2, axis=0)
        self.signs = np.array(list(itertools.product([False, True], repeat=8)))
        self.mu = (self.nu[:, None]*self.beta)[1:].ravel()
        w = self.mu[None, :] * np.where(self.signs, tau, 1-tau)
        xtw = X.T[None, :, :]*w[:, None, :]
        self.maps = self.X @ np.linalg.solve(xtw @ X, xtw)
        self.opt = self.fixed(as_matrix(weights(self.r, self.beta, tau)))
        np.testing.assert_array_less(self.opt[1:, 0], self.opt[1:, 1])
        np.testing.assert_allclose(self.opt[0, 0]-self.opt[0, 1], delta, atol=1e-11)
        np.testing.assert_allclose(self.map(self.opt, 'AB') @ self.opt.ravel(),
                                   self.map(self.opt, 'population') @ self.opt.ravel(), atol=1e-10)

    def fitted(self, q):
        scores = q[1:].ravel()
        vals = self.maps @ scores
        dif = scores - vals.repeat(2, axis=1)
        valid = np.all(np.where(self.signs, dif >= -1e-11, dif <= 1e-11), axis=1)
        idx = np.flatnonzero(valid)
        assert len(idx)
        assert np.ptp(vals[idx], axis=0).max() < 1e-9
        return self.maps[idx[0]]

    def map(self, q, rule):
        w = weights(q, self.beta, self.tau, self.n if rule in ('C', 'FEQ') else None)
        F = as_matrix(w)
        if rule == 'AB':
            F[1:, 2:] = self.fitted(q)
        if rule in ('C', 'population_MSE'):
            F[1:] = self.L @ F[1:]
        return F

    def fixed(self, F):
        return np.linalg.solve(np.eye(10)-self.gamma*self.P.reshape(10, 5)@F, self.r.ravel()).reshape(5, 2)

    def perturb(self, t):
        q = self.opt.copy()
        q[1:] += t*np.array([self.R, -self.R, 1., -1.])[:, None]
        return q

    def evaluate(self, q):
        # Execute the preferred action whenever it appears in the bank.
        prob = np.where(q[:, 1] > q[:, 0], 1-self.beta[:, 0]**self.n, self.beta[:, 1]**self.n)
        policy = np.stack([1-prob, prob], axis=1)
        kernel = np.einsum('ia,iaj->ij', policy, self.P)
        rewards = (policy*self.r).sum(1)
        return float(np.linalg.solve(np.eye(5)-self.gamma*kernel, rewards)[0])

    def fit_trajectory(self, rule, x, steps=160):
        q = self.perturb(x)
        gaps = []
        for j in range(steps):
            F = self.map(q, rule)
            v = F @ q.ravel()
            population = self.map(q, 'population') @ q.ravel()
            err = (v-population)[1:].reshape(2, 2).mean(0)
            new = self.r + self.gamma*(self.P @ v)
            gap = new[0, 1]-new[0, 0]
            if j:
                np.testing.assert_allclose(gap+self.delta, self.d*(gaps[-1]+self.delta)
                                           +self.gamma*(err[0]-err[1]), atol=1e-10)
            gaps.append(gap)
            q = new
        # Sign-consistent fixed table, solving the full 10 by 10 Bellman system.
        qstar = self.fixed(self.map(q, rule))
        V = self.map(qstar, rule) @ qstar.ravel()
        np.testing.assert_allclose(qstar, self.r+self.gamma*self.P@V, rtol=0, atol=2e-10)
        limit = float(qstar[0, 1]-qstar[0, 0])
        np.testing.assert_allclose(gaps[-1], limit, atol=1e-9)
        residual = qstar-V[:, None]
        score = (self.beta*np.where(residual >= 0, self.tau, 1-self.tau)*residual).sum(1)
        if rule == 'AB':
            np.testing.assert_allclose(self.X.T @ score[1:], 0, atol=1e-10)
        e = self.map(qstar, 'population') @ qstar.ravel()
        diff = (V-e)[1:].reshape(2, 2).mean(0)
        np.testing.assert_allclose((1-self.d)*(limit+self.delta), self.gamma*(diff[0]-diff[1]), atol=1e-10)
        return np.array(gaps), dict(gap=limit, initial_gain=(gaps[1]+self.delta)/(gaps[0]+self.delta),
                                    score_rms_core=float(np.sqrt(np.mean(score[1:]**2))),
                                    residual_contrast=float(diff[0]-diff[1]), J=self.evaluate(qstar))


def check(gamma, x):
    env = Problem(gamma)
    traces, result = {}, {}
    for method in ('AB', 'population', 'C', 'population_MSE', 'FEQ'):
        traces[method], result[method] = env.fit_trajectory(method, x)
    d = env.d
    expected = dict(AB=100*d/77, population=d, C=.8*d, population_MSE=.8*d, FEQ=d)
    for key, gain in expected.items():
        np.testing.assert_allclose(result[key]['initial_gain'], gain, atol=2e-8, rtol=0)
    np.testing.assert_allclose(traces['population'], traces['FEQ'], atol=1e-10)
    np.testing.assert_allclose(traces['C'], traces['population_MSE'], atol=1e-10)
    t = 9*d/(1033-824*d)
    np.testing.assert_allclose(result['AB']['gap'], 3*t/.9-env.delta, atol=1e-10)
    assert result['AB']['gap'] > 0
    assert result['AB']['score_rms_core'] > 0
    loss = env.delta*(1-2**(1-env.n))*(1-d)/((1-gamma)*(1+gamma*env.rho))
    for key in ('population', 'C', 'population_MSE', 'FEQ'):
        np.testing.assert_allclose(result[key]['gap'], -env.delta, atol=1e-10)
        np.testing.assert_allclose(result[key]['J']-result['AB']['J'], loss, atol=1e-9)
    result['loss'] = loss
    result['first_reversal_cycle'] = int(np.flatnonzero(traces['AB'] > 0)[0]+1)
    # The sign of the initial perturbation matters. Starting in the other
    # direction gives a biased critic with the correct decision.
    _, opposite = env.fit_trajectory('AB', -x)
    np.testing.assert_allclose(opposite['gap'], -3*t/.9-env.delta, atol=1e-10)
    result['opposite_start_gap'] = opposite['gap']
    return traces, result


def check_boundary():
    tests = []
    for tau in (.55, .65, .75, .85, .9, .95):
        c = 2*np.sqrt(tau*(1-tau))
        for gamma in (.98*c, c+.4*(1-c)):
            R = gamma/(2*(1-tau))
            rho = .001
            env = Problem(gamma, tau, rho, rho, R)
            h = (1-rho)*tau + rho*(1-tau)
            gain = env.d*R/(h+(1-h)*R**2)
            q = env.perturb(1e-6)
            out = env.r + gamma*(env.P @ (env.map(q, 'AB') @ q.ravel()))
            measured = (out[3, 0]-out[4, 0])/2e-6
            np.testing.assert_allclose(measured, gain, rtol=2e-6)
            assert (measured > 1) == (gamma > c)
            tests.append(dict(tau=tau, gamma=gamma, threshold=c, predicted=gain, measured=measured))
    return tests


def check_banks():
    rows = []
    for n in (1, 3, 9, 16, 32):
        env = Problem(.995, n=n)
        _, fitted = env.fit_trajectory('AB', 1e-4)
        _, direct = env.fit_trajectory('FEQ', 1e-4)
        _, scalar = env.fit_trajectory('C', 1e-4)
        for info in (direct, scalar):
            np.testing.assert_allclose(info['gap'], -env.delta, atol=1e-10)
        loss = env.delta*(1-2**(1-n))*(1-env.d)/((1-env.gamma)*(1+env.gamma*env.rho))
        np.testing.assert_allclose(direct['J']-fitted['J'], loss, atol=1e-9)
        rows.append(dict(N=n, loss=loss, direct_gap=direct['gap'], scalar_gap=scalar['gap']))
    return rows


def draw(target, traces):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({"pdf.fonttype": 42})
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.1, 2.55), layout='constrained')
    for key, label, col, sty in [('AB', 'A/B', '#ae452c', '-'), ('FEQ', 'Direct (FEQ or population)', '#176a92', '--'),
                                 ('C', 'Scalar fit (C or population)', '#207458', ':')]:
        x = np.arange(1, len(traces[key])+1)
        y = traces[key]
        a.semilogy(x[:35], y[:35]+.05, label=label, color=col, ls=sty, lw=2.0)
        b.plot(x[:70], y[:70], color=col, ls=sty, lw=2.0)
    a.set_ylabel(r'Gap error $D_j+\Delta$')
    b.set_ylabel(r'Action gap $D_j$')
    b.axhline(0, c='#4a5260', lw=.9, zorder=0)
    b.text(2, .004, 'Wrong ranking', size=8)
    b.text(46, -.043, 'True gap', size=8)
    a.legend(loc='lower left', frameon=False, fontsize=8)
    for ax in (a, b):
        ax.set_xlabel('Exact fitted cycle')
        ax.spines[['top', 'right']].set_visible(False)
        ax.tick_params(labelsize=8)
        ax.grid(axis='y', alpha=.14)
    fig.savefig(target/'decision_gap.pdf')
    fig.savefig(target/'decision_gap.png', dpi=175)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    dest = parser.parse_args().output
    dest.mkdir(parents=True, exist_ok=True)
    x = 1e-4
    report = dict(t0=x, boundary=check_boundary(), banks=check_banks())
    for gamma in (.995, .999):
        traces, report[str(gamma)] = check(gamma, x)
        with (dest/f'cycles_{gamma}.csv').open('w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['cycle', *traces])
            writer.writerows((i, *row) for i, row in enumerate(zip(*traces.values()), 1))
        if gamma == .995:
            draw(dest, traces)
    (dest/'checks.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
