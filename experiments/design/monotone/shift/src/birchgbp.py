"""Finite Gaussian BP diagnostic. Run from relay with python3 -B shift/src/birchgbp.py.

All operators are materialized to audit every possible observed edge. Only
the synchronous cavity sweeps are local. Grounding/Schur recovery, the
fixed right inverse for conservation, dense symmetrization and spectral
normalization use global operations. Seconds are CPU wall times for
forming full operators, not network latencies or per-edge query times.
"""
import csv
import os
from pathlib import Path
from time import perf_counter

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np


def timed(fn):
    samples = []
    for _ in range(3):
        start = perf_counter()
        ans = fn()
        samples.append(perf_counter() - start)
    return ans, sorted(samples)[1]


def grounded(C, steps):
    # C = A diag(x). The graph has triangles and all weights are
    # positive, so L has full rank. Grounding enables walk summability.
    # The last coordinate is recovered, not fixed as a gauge.
    L = C @ C.T
    d, ell = L.diagonal()[:-1], L[:-1, -1]
    off = L[:-1, :-1] - np.diag(d)
    rhs = np.column_stack((np.eye(len(L))[:-1], ell))
    prec = np.zeros_like(off)
    info = np.zeros((*off.shape, rhs.shape[1]))
    for _ in range(steps):
        a = (d + prec.sum(0))[:, None] - prec.T
        h = (rhs + info.sum(0))[:, None, :] - info.swapaxes(0, 1)
        assert a.min() > 0
        weight = -off / a
        prec, info = weight * off, weight[:, :, None] * h
    denom = d + prec.sum(0)
    assert denom.min() > 0
    Y = (rhs + info.sum(0)) / denom[:, None]
    U, v = Y[:, :-1], Y[:, -1]
    schur = L[-1, -1] - ell @ v
    assert schur > 0
    last = (np.eye(len(L))[-1] - ell @ U) / schur
    inverse = np.vstack((U - np.outer(v, last), last))
    return np.eye(C.shape[1]) - C.T @ inverse @ C, schur / L[-1, -1]


def correct(raw, C, right, x):
    # right = A^T (A A^T)^(-1) is cached once per graph. F fixes ker C
    # and maps into ker C. Consequently F F^T = P + (F-P)(F-P)^T.
    F = raw - (right @ (C @ raw)) / x[:, None]
    gram = F @ F.T
    norm2 = np.linalg.eigvalsh(gram)[-1]
    return gram / norm2, norm2, F


def matching_bank(r, i, j, rng):
    # Shift lift of a K_{2,2,2} factorization with independent relabeling.
    n, k = 3*r, r//2
    nodes = np.array([r*g + rng.permutation(r) for g in range(3)]).reshape(3, 2, k)
    bank = np.zeros((2*r, len(i)))
    edge = np.full((n, n), -1, int)
    edge[i, j] = np.arange(len(i))
    for u in range(2):
        for v in range(2):
            for s in range(k):
                for g, a, h, b in ((0, u, 1, v), (0, 1-u, 2, u^v),
                                    (1, 1-v, 2, 1-(u^v))):
                    z = edge[nodes[g, a], np.roll(nodes[h, b], -s)]
                    assert z.min() >= 0
                    bank[(2*u+v)*k+s, z] = 2/n
    assert np.allclose(bank.mean(0), 1/len(i))
    return bank


def cases(r, i, j):
    D = np.full(len(i), 1/len(i))
    yield "uniform", 0, 0., D
    for seed in (1, 2, 3):
        g = np.random.default_rng(86000000 + 100*r + seed)
        bank = matching_bank(r, i, j, g)
        mixed = g.dirichlet(np.full(2*r, .25)) @ bank
        for name, rho, q in (("single", .5, bank[0]), ("single", .95, bank[0]),
                             ("mixture", .95, mixed)):
            yield name, seed, rho, (1-rho)*D + rho*q


def audit(M, A, x, mu, null, J, prefix):
    # Exact average over both possible observed bits conditional on each edge.
    # Only balanced operators admit the MSE interpretation. For raw truncation
    # the drift is a formal reward diagnostic, even if the update is infeasible.
    step, base = .9, .4
    dx = step*x[:, None]*M
    pos = x[:, None] + (1-base)*dx
    neg = x[:, None] - base*dx
    def drift(reward):
        return (reward @ (pos-x[:, None])) @ (x*reward) + \
               (reward @ (neg-x[:, None])) @ (x*(1-reward))
    bal = max(np.abs(A @ q - 2/len(A)).max() for q in (pos, neg))
    values = dict(bal=bal, low=min(pos.min(), neg.min()), drift=drift(mu),
                  null=drift(null), jerr=np.linalg.norm(dx*x/step - J)/np.linalg.norm(J))
    return {prefix+"_"+k: v for k, v in values.items()}


def graph(r):
    n = 3*r
    i, j = np.triu_indices(n, 1)
    i, j = i[i//r != j//r], j[i//r != j//r]
    m = len(i)
    A = (np.eye(n)[i] + np.eye(n)[j]).T
    right, setup = timed(lambda: np.linalg.solve(A @ A.T, A).T)
    assert np.max(abs(A @ right - np.eye(n))) < 1e-12
    # Fixed synthetic empirical binary law and a separate singleton-cut law
    # with exactly additive disagreement. Neither is used to fit the solver.
    rng = np.random.default_rng(87000000 + r)
    X = rng.integers(0, 2, (96, n))
    mu = (X[:, i] != X[:, j]).mean(0)
    null = rng.dirichlet(np.ones(n)) @ A
    for case, seed, rho, x in cases(r, i, j):
        assert x.min() > 0 and np.max(abs(A @ x - 2/n)) < 1e-12
        C = A*x
        Z = np.linalg.qr(C.T, mode="complete")[0][:, n:]
        P = Z @ Z.T
        J = x[:, None]*P*x
        direct, sec = timed(lambda: np.eye(m) - C.T @ np.linalg.solve(C @ C.T, C))
        err = abs(P-direct).max()
        assert err < 1e-8
        ref = audit(P, A, x, mu, null, J, "exact")
        signal = mu @ J @ mu
        assert signal > 0 and abs(ref["exact_drift"]-.9*signal) < 1e-12
        for it in (0, 1, 2, 4, 8, 16, 32, 64, 128, 256):
            (raw, schur), bp = timed(lambda: grounded(C, it))
            (M, scale, F), fix = timed(lambda: correct(raw, C, right, x))
            # Generalized min/max reward drift ratios on the signal quotient.
            rel = np.linalg.eigvalsh(Z.T @ M @ Z)
            defect2 = np.linalg.norm(F-P, 2)**2
            lower = 1/(1+defect2)
            full = np.linalg.eigvalsh(M)
            before = audit(raw, A, x, mu, null, J, "raw")
            after = audit(M, A, x, mu, null, J, "fixed")
            ratio = after["fixed_drift"]/ref["exact_drift"]
            # m > 2n leaves an unaffected direction in ker C, attaining lower.
            assert abs(rel[0]-lower) < 1e-8 and rel[0]-1e-8 <= ratio <= 1+1e-8
            assert full[0] >= -1e-10 and abs(full[-1]-1) < 1e-10
            assert after["fixed_bal"] < 1e-10 and after["fixed_low"] > 0
            assert abs(after["fixed_null"]) < 1e-10
            assert abs(after["fixed_drift"] - .9*(x*mu) @ M @ (x*mu)) < 1e-10
            yield dict(r=r, n=n, m=m, case=case, seed=seed, rho=rho, it=it,
                       xmin=x.min(), xmax=x.max(), schur_ratio=schur, signal=signal,
                       direct_err=err, defect2=defect2, bound=lower, rel_min=rel[0],
                       rel_max=rel[-1], rel_observed=ratio, scale=scale,
                       setup_sec=setup, direct_sec=sec, gbp_sec=bp, fix_sec=fix,
                       total_sec=bp+fix, **ref, **before, **after)


if __name__ == "__main__":
    rows = [row for r in (4, 8) for row in graph(r)]
    assert len(rows) == 200
    path = Path("results/shift/birch-gbp0.csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(path, len(rows), "rows, maximum corrected balance error",
          max(row["fixed_bal"] for row in rows), flush=True)
