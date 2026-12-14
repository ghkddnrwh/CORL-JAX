"""Check the theorem against the original eight weighted rows; draw the phase portrait."""
import argparse
import itertools
import json
import math
from functools import lru_cache
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt

EDGE = 77 / 1476
FAR_EDGE = 45 / 4
CRITICAL = 154 / 177


def closed_fit(t):
    x = abs(t)
    if x <= EDGE:
        w = 59 * x / 77
    elif x <= FAR_EDGE:
        w = (619 * x + 9) / 1033
    else:
        w = 3 * x / 5
    return math.copysign(w, t)


class PopulationFits:
    def __init__(self):
        group, z, action = np.array(list(itertools.product((0, 1), (-1, 1), (0, 1)))).T
        p = np.where(group == 0, 0.9, 0.1)
        self.prob = 0.25 * np.where(action == 1, p, 1 - p)
        self.group, self.z, self.action = group, z, action
        self.q_features = np.column_stack((action, group == 0, group == 1, z))
        self.v_features = np.column_stack((group == 0, group == 1, (1 + group) * z))
        self.q_solver = self.solver(self.q_features, self.prob)
        self.v_solver = self.solver(self.v_features, self.prob)
        self.signs = np.array(list(itertools.product((False, True), repeat=len(z))))
        self.v_solvers = np.array([
            self.solver(self.v_features, self.prob * np.where(s, 0.9, 0.1))
            for s in self.signs
        ])

    @staticmethod
    def solver(features, weights):
        weighted = features.T * weights
        return np.linalg.solve(weighted @ features, weighted)

    def value(self, q):
        return self.value_rows(self.q_features @ q)

    def value_rows(self, outputs):
        params = self.v_solvers @ outputs
        residuals = outputs - params @ self.v_features.T
        compatible = np.all(np.where(self.signs, residuals, -residuals) >= -2e-12, axis=1)
        solutions = params[compatible]
        if not len(solutions):
            raise AssertionError("No sign-consistent expectile minimizer")
        # Ties can represent one and the same optimum in several sign cells.
        np.testing.assert_allclose(solutions - solutions[0], 0, atol=2e-10)
        return solutions[0]

    def critic(self, v, gamma):
        return self.q_solver @ (self.action + gamma * (self.v_features @ v))

    def direct_and_mse(self, q, n, gamma):
        # Enumerate binomial bank counts. Bisection of the score provides a
        # label solver independent of the rational formula used in the proof.
        group_mean = [binary_weight(p, n) for p in (0.9, 0.1)]
        target = np.asarray(group_mean)[self.group] + q[1:3][self.group] + q[3] * self.z
        direct_q = self.q_solver @ (self.action + gamma * target)
        mse_q = self.critic(self.v_solver @ target, gamma)
        return direct_q[3], mse_q[3]


@lru_cache(maxsize=None)
def binary_weight(p, n):
    if n is None:
        return 0.9 * p / (0.9*p + 0.1*(1-p))
    ks = np.arange(n + 1)
    lo, hi = np.zeros(n + 1), np.ones(n + 1)
    for _ in range(58):
        mid = (hi + lo) / 2
        score = 0.9 * ks * (1 - mid) - 0.1 * (n - ks) * mid
        lo, hi = np.where(score > 0, mid, lo), np.where(score > 0, hi, mid)
    labels = (lo + hi) / 2
    np.testing.assert_allclose(labels, 9 * ks / (n + 8 * ks), atol=2e-15)
    mass = [math.comb(n, k) * p**k * (1-p)**(n-k) for k in range(n+1)]
    return float(labels @ mass)


def binary_label(q, p, n):
    low, high = sorted(q)
    p_high = p if q[1] >= q[0] else 1-p
    return low + (high-low)*binary_weight(float(p_high), n)


def check_recurrent(fit, gamma, rho=0.1, n=9, k=9):
    # State order is root, (1,-), (1,+), (2,-), (2,+). Root actions are -, +.
    transition = np.zeros((5, 2, 5))
    transition[0, 0, [1, 3]] = 0.5
    transition[0, 1, [2, 4]] = 0.5
    for s in range(1, 5):
        transition[s, :, 0] = rho
        transition[s, :, s] = 1-rho
    reward = np.array([[0.1, 0], [0, 1], [0, 1], [0, 1], [0, 1]])
    behavior = np.array([0.5, 0.9, 0.9, 0.1, 0.1])
    state_mass = np.r_[rho, np.full(4, 0.25)] / (1+rho)
    behavior_pi = np.column_stack((1-behavior, behavior))
    behavior_trans = np.einsum("sa,sak->sk", behavior_pi, transition)
    np.testing.assert_allclose(state_mass @ behavior_trans, state_mass, atol=2e-15)
    assert np.all(state_mass[:, None] * behavior_pi > 0)

    # Construct the correct population critic by solving its value equation
    # under the expectile-reweighted better action in each state.
    high_weights = np.array([binary_weight(float(p), None) for p in behavior])
    high_weights[0] = 1 - binary_weight(0.5, None)
    expectile_pi = np.column_stack((1-high_weights, high_weights))
    transition_e = np.einsum("sa,sak->sk", expectile_pi, transition)
    v = np.linalg.solve(np.eye(5)-gamma*transition_e, (expectile_pi*reward).sum(1))
    q0 = reward + gamma*(transition @ v)
    np.testing.assert_allclose(q0[0, 0]-q0[0, 1], 0.1, atol=1e-12)
    t0 = 0.0001
    q0[1:] += t0 * np.array([-1, 1, -1, 1])[:, None]
    d = gamma*(1-rho)
    star = 27*d/(2066-1857*d)
    measured = {}
    for method in ("expectile_fitted", "direct_finite", "finite_label_V", "direct_population"):
        q = q0.copy()
        for _ in range(700):
            count = None if method in ("expectile_fitted", "direct_population") else n
            values = np.array([binary_label(row, p, count) for row, p in zip(q, behavior)])
            if method == "expectile_fitted":
                # Center group intercepts before solving all 256 systems.
                offsets = q[[1, 3], 0]
                rows = q[1:].ravel() - offsets[fit.group]
                coeff = fit.value_rows(rows)
                coeff[:2] += offsets
                values[1:] = (fit.v_features @ coeff)[::2]
            elif method == "finite_label_V":
                coeff = fit.v_solver @ np.repeat(values[1:], 2)
                values[1:] = (fit.v_features @ coeff)[::2]
            labels = reward + gamma*(transition @ values)
            coeff = fit.q_solver @ labels[1:].ravel()
            q = labels.copy()
            q[1:] = (fit.q_features @ coeff).reshape(4, 2)
        predicted = star if method == "expectile_fitted" else 0.
        root_gap = q[0, 1]-q[0, 0]
        np.testing.assert_allclose(coeff[3], predicted, atol=3e-10)
        np.testing.assert_allclose(root_gap, 2*predicted/(1-rho)-0.1, atol=1e-9)
        prob_one = np.where(q[:, 1]>q[:, 0], 1-(1-behavior)**k, behavior**k)
        pi = np.column_stack((1-prob_one, prob_one))
        deployed_trans = np.einsum("sa,sak->sk", pi, transition)
        deployed_v = np.linalg.solve(np.eye(5)-gamma*deployed_trans, (pi*reward).sum(1))
        measured[method] = dict(root_gap=float(root_gap), signed_coefficient=float(coeff[3]),
                                evaluated_return=float(deployed_v[0]))
    gap = measured["direct_finite"]["evaluated_return"]-measured["expectile_fitted"]["evaluated_return"]
    occupancy = (1-d)/((1-gamma)*(1+gamma*rho))
    expected = 0.1*(1-2*(0.5**k))*occupancy
    np.testing.assert_allclose(gap, expected, rtol=2e-10)
    return dict(gamma=gamma, reset_probability=rho, training_candidates=n, deployment_candidates=k,
                updates=700, methods=measured, evaluated_return_gap=gap, derived_return_gap=expected)


def check():
    fit = PopulationFits()
    rng = np.random.default_rng(20261213)
    # Cover both reflections, all breakpoints (including the low-group
    # intercept switch), the tails, and arbitrarily near the boundaries.
    low_switch = (0.5 * 1033 - 18) / 205
    knots = np.array([0, EDGE, low_switch, FAR_EDGE])
    near = (knots[:, None] + np.array([-1e-9, 0, 1e-9])).ravel()
    points = np.unique(np.r_[near, -near, np.linspace(-22, 22, 301), rng.uniform(-1, 1, 201)])
    discounts = (0.8, CRITICAL, 0.995, 0.999)
    value_error, critic_error, control_error = 0.0, 0.0, 0.0
    for t in points:
        q = np.r_[1.0, rng.normal(size=2), t]
        v = fit.value(q)
        value_error = max(value_error, abs(v[2] - closed_fit(t)))
        for g in discounts:
            q_next = fit.critic(v, g)
            expected = np.r_[1.0, g * v[:2], 1.5 * g * closed_fit(t)]
            critic_error = max(critic_error, float(np.max(np.abs(q_next - expected))))
    for n, g, t in itertools.product((1, 3, 9, 32), discounts, (-0.83, 0, 0.37)):
        q = np.r_[1., rng.normal(size=2), t]
        direct, mse = fit.direct_and_mse(q, n, g)
        control_error = max(control_error, abs(direct - g*t), abs(mse - 0.9*g*t))
    assert max(value_error, critic_error, control_error) < 1e-10
    limiting = []
    for g in discounts:
        for t0 in (1e-4, -1e-4, 0.7, -0.7):
            # Subtract group intercepts in the V fit by translation to avoid
            # cancellation when the common discounted offset approaches 1000.
            t = t0
            for _ in range(1200):
                v = fit.value(np.r_[1., 0., 0., t])
                t = fit.critic(v, g)[3]
            if g < CRITICAL:
                limit = 0
            elif g == CRITICAL:
                limit = np.clip(t0, -EDGE, EDGE)
            else:
                limit = math.copysign(27 * g / (2066 - 1857 * g), t0)
            assert abs(t-limit) < 2e-12, (g, t0, t, limit)
            limiting.append(dict(effective_discount=g, initial=t0, fitted_odd=t, theoretical_odd=float(limit)))
    return dict(distinct_inputs=len(points), sign_patterns=len(fit.signs),
                max_value_coefficient_error=value_error, max_critic_fit_error=critic_error,
                max_control_error=control_error, cycles=1200, independent_limits=limiting,
                recurrent_mdp=[check_recurrent(fit, g) for g in (0.995, 0.999)])


def render(path):
    gamma, rho, t0 = 0.995, 0.1, 1e-4
    g = gamma*(1-rho)
    star = 27*g/(2066-1857*g)
    fig, axes = plt.subplots(1, 2, figsize=(9.1, 3.35), constrained_layout=True)
    x = np.linspace(-0.082, 0.082, 721)
    drift = np.array([1.5*g*closed_fit(t)-t for t in x])
    ax = axes[0]
    ax.axhline(0, color="0.55", linewidth=0.8)
    ax.plot(x, drift, color="#9D3D26", lw=2)
    ax.scatter([-star, star], [0, 0], c="#9D3D26", zorder=3, label="attracting")
    ax.scatter([0], [0], edgecolor="#9D3D26", facecolor="white", zorder=4, label="repelling")
    ax.set(xlabel=r"Odd critic coefficient $t$", ylabel=r"One-cycle drift $F_d(t)-t$")
    ax.legend(frameon=False, fontsize=9)
    ax = axes[1]
    # The readout is identical across methods in the communicating MDP.
    steps = np.arange(1, 311)
    ti = t0
    gaps = []
    for _ in steps:
        ti = 1.5*g*closed_fit(ti)
        gaps.append(2*ti/(1-rho)-0.1)
    ax.axhline(0, color="0.55", linewidth=0.8)
    ax.plot(steps, gaps, lw=2, color="#9D3D26", label="expectile-fitted V")
    ax.plot(steps, 2*g**steps*t0/(1-rho)-0.1, lw=2.8, color="#276C8A", label="direct FEQ")
    ax.plot(steps, 2*(0.9*g)**steps*t0/(1-rho)-0.1, ls="--", color="#e2a54d",
            label="finite-label MSE V")
    ax.set(xlabel="Exact regression cycles", ylabel=r"Estimated root gap $Q(+)-Q(-)$")
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    out = parser.parse_args().output
    out.mkdir(parents=True, exist_ok=True)
    results = check()
    (out / "verification.json").write_text(json.dumps(results, indent=2) + "\n")
    render(out / "phase_portrait.pdf")
    print(json.dumps({k: v for k, v in results.items() if k not in ("independent_limits", "recurrent_mdp")}, indent=2))
