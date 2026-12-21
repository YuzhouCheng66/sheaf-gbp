"""Binary broadcast on 15 sites, with three Gaussian protocols on four layouts.

Run python3 -B binary.py >binary.json. Only NumPy and protocol.py are required.
When risk.py is present the outward variance-only update is also executed.

The prior is a positive, zero-field spin tree with E[X_child|X_parent]=rho*X_parent.
At every site the observed information h_i equals tau_i X_i + sqrt(tau_i) N_i.
Site s alone sees the extra positive precision delta. Its two values are an
equal-weight test design, not a continuous prior for a dimension lower bound.
Conditional on delta all information vectors have full support. The Gaussian
innovation tree shares the spin law's first two moments, hence GBP gives the
population best affine predictor conditional on delta. Its posterior variance
equals the conditional *average* squared affine error, not the spin variance at h.

An exact tree sum-product calculation gives the nonlinear Bayes benchmark.
We also fit no data: a single cubic of the delivered root mean uses public
population moments integrated over both precisions. Its extra communication
is zero. This finite noisy non-star example does not test the asymptotic star
constant, the cost of learning the prior, or optimality against arbitrary BP.

Per precision, each protocol is executed on basis inputs and several random
observations, then its verified linear operator is applied in batch. Payload
counts are for one solve. Layouts are logical trees with equal edge counts.
The separate line-forwarding column counts fixed-path scalar hops if the
physical network is 0--1--...--14. Setup, headers and timing are excluded.
"""
import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_name] = "1"

import json
from pathlib import Path

import numpy as np

import protocol
if Path(__file__).with_name("risk.py").is_file():
    import risk
else:
    risk = None


N, S, RHO = 15, 1, 0.8
DELTAS, ROWS, SEED = (0.07, 1.6), 32768, 63104
TYPE = [1] * N
PARENT = (np.arange(1, N) - 1) // 2
NATIVE = [(int(a), b) for b, a in enumerate(PARENT, 1)]
PERM = [0, 1, 10, 14, 8, 7, 12, 4, 9, 13, 2, 11, 6, 5, 3]
LAYOUTS = {
    "broadcast_tree": NATIVE,
    "permuted_same_shape": [(PERM[a], PERM[b]) for a, b in NATIVE],
    "index_path": [(i, i + 1) for i in range(N - 1)],
    "star_at_source": [(S, i) for i in range(N) if i != S],
}
BASE = np.where(np.arange(N) >= N // 2, 1.2, 0.02)


def prior():
    # Tree innovations X_b - rho X_a are pairwise uncorrelated.
    A = np.eye(N)
    A[np.arange(1, N), PARENT] = -RHO
    A[1:] /= np.sqrt(1 - RHO**2)
    J = A.T @ A
    spins = 2.0 * ((np.arange(1 << N)[:, None] >> np.arange(N)) & 1) - 1
    p = 0.5 * np.prod((1 + RHO * spins[:, 1:] * spins[:, PARENT]) / 2, axis=1)
    np.testing.assert_allclose(p.sum(), 1., atol=1e-13)
    np.testing.assert_allclose(spins.T @ (spins * p[:, None]), np.linalg.inv(J),
                               atol=1e-12, rtol=0.)
    return J + np.diag(BASE), spins, p


def exact_bp(h):
    """Return posterior spin means. Each direction sends one scalar field."""
    field = h.copy()
    up = {}
    for a, b in reversed(NATIVE):
        up[b] = np.arctanh(RHO * np.tanh(field[:, b]))
        field[:, a] += up[b]
    for a, b in NATIVE:
        field[:, b] += np.arctanh(RHO * np.tanh(field[:, a] - up[b]))
    return np.tanh(field)


def root_moments(C, tau, spins, p):
    """Conditional on X, g=(C h)_0 has mean u and variance v."""
    u = spins @ (C[0] * tau)
    v = C[0]**2 @ tau
    a = u**2
    m2 = p @ (a + v)
    m4 = p @ (a**2 + 6*v*a + 3*v**2)
    m6 = p @ (a**3 + 15*v*a**2 + 45*v**2*a + 15*v**3)
    xg3 = (p * spins[:, 0]) @ (u**3 + 3*v*u)
    np.testing.assert_allclose(m2, 1 - C[0, 0], atol=1e-12, rtol=0.)
    return np.array([m2, m4, m6, xg3])


def count(data):
    return {"scalars": sum(x.size for x in data.values()),
            "line_scalar_hops": sum(abs(i-j) * x.size for (i, j), x in data.items())}


def routes(plans, h, delta, C):
    evidence = {}
    D = np.array([[delta]])
    for name, (plan, variance) in plans.items():
        row = {"rank_sum_both_directions": sum(plan.r.values()),
               "update_rank_sum": sum(plan.t.values()),
               "max_rank": max(plan.r.values())}
        for mode in ("compressed", "full", "feedback"):
            actual = [plan.solve(x, D, mode) for x in np.vstack((np.eye(N), h[:3]))]
            mapping = np.column_stack([m for m, _ in actual[:N]])
            np.testing.assert_allclose(mapping, C, rtol=0., atol=2e-11)
            routed = h @ mapping.T
            baseline = h @ C.T
            err = float(np.max(np.abs(routed - baseline)))
            np.testing.assert_allclose(routed, baseline, rtol=0., atol=2e-10)
            np.testing.assert_allclose([x for x, _ in actual[N:]], routed[:3],
                                       rtol=0., atol=2e-11)
            load = count(actual[-1][1])
            for _, data in actual:
                if count(data) != load or set(data) != set(plan.r):
                    raise AssertionError("inconsistent directed traffic")
                for edge, vec in data.items():
                    r = plan.r[edge]
                    k = {"full": r, "compressed": plan.t[edge], "feedback": 0}[mode]
                    if vec.shape != (r + k*(k+1)//2,):
                        raise AssertionError("packet shape mismatch")
            row[mode] = dict(load, max_mean_error=err)
        if variance is not None:
            values, data = variance.solve(D)
            v = np.array([values[i][0] for i in range(N)])
            np.testing.assert_allclose(v, np.diag(C), rtol=0., atol=2e-11)
            extra = count(data)
            row["feedback_plus_variances"] = {
                k: extra[k] + row["feedback"][k] for k in extra}
            row["max_gaussian_variance_error"] = float(np.max(np.abs(v - np.diag(C))))
        evidence[name] = row
    return evidence


def stats(a):
    return {"mean": float(np.mean(a)), "se": float(np.std(a, ddof=1)/np.sqrt(len(a)))}


def main():
    J0, spins, p = prior()
    plans = {name: (protocol.prepare(J0, TYPE, tree, S),
                    risk.prepare(J0, TYPE, tree, S) if risk is not None else None)
             for name, tree in LAYOUTS.items()}
    regimes = []
    for delta in DELTAS:
        tau = BASE.copy()
        tau[S] += delta
        C = np.linalg.inv(J0 + np.diag(tau - BASE))
        regimes.append((tau, C, root_moments(C, tau, spins, p)))

    # E[X_root*g]=E[g^2] for either precision. Residualize the cubic
    # against g under the equal mixture. Coefficients are fixed at deployment.
    m2, m4, m6, xg3 = np.mean([v for _, _, v in regimes], axis=0)
    alpha = m4 / m2
    denom = m6 - m4**2 / m2
    beta = (xg3 - m4) / denom
    gain = beta**2 * denom
    answer = dict(seed=SEED, draws_per_precision=ROWS, rho=RHO, source=S,
                  precision_increments=DELTAS, baseline_precisions=BASE.tolist(),
                  layouts=LAYOUTS, source_prior="uniform binary root, independent edge flips",
                  population_cubic=dict(alpha=alpha, beta=beta,
                                        formula="g + beta*(g**3-alpha*g)",
                                        root_affine_mse=1-m2, root_mse_gain=gain,
                                        root_cubic_mse=1-m2-gain),
                  discrete_bp_native=dict(scalars=2*len(NATIVE),
                                          line_scalar_hops=2*sum(b-a for a,b in NATIVE)),
                  regimes=[])
    rng = np.random.default_rng(SEED)
    for delta, (tau, C, moments) in zip(DELTAS, regimes):
        X = spins[rng.choice(len(p), ROWS, p=p)]
        h = X*tau + rng.standard_normal(X.shape)*np.sqrt(tau)
        b = exact_bp(h)
        # Independent check of the discrete posterior on three draws.
        logits = h[:3] @ spins.T + np.log(p)
        prob = np.exp(logits - logits.max(axis=1, keepdims=True))
        np.testing.assert_allclose(b[:3], prob @ spins / prob.sum(axis=1, keepdims=True),
                                   atol=2e-12, rtol=0.)
        g = h @ C.T
        z, oracle = g[:, 0], b[:, 0]
        cubic = z + beta*(z**3 - alpha*z)
        v2, v4, v6, mixed = moments
        delta_gain = 2*beta*(mixed-v4)-beta**2*(v6-2*alpha*v4+alpha**2*v2)
        root_gap = (z-oracle)**2
        cubic_gap = (cubic-oracle)**2
        answer["regimes"].append(dict(
            delta=delta, routes=routes(plans, h, delta, C),
            root=dict(affine_mse_exact=C[0, 0], cubic_mse_exact=C[0, 0]-delta_gain,
                      affine_mse_mc=stats((X[:, 0]-z)**2),
                      bayes_mse_mc=stats(1-oracle**2), affine_excess_mc=stats(root_gap),
                      cubic_excess_mc=stats(cubic_gap),
                      cubic_gain_mc=stats(root_gap-cubic_gap)),
            all_sites=dict(affine_mse_exact=float(np.trace(C)/N),
                           affine_mse_mc=stats(np.mean((X-g)**2, axis=1)),
                           bayes_mse_mc=stats(np.mean(1-b**2, axis=1)),
                           affine_excess_mc=stats(np.mean((g-b)**2, axis=1)))))
    print(json.dumps(answer, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
