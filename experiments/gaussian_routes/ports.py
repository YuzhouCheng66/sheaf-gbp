"""Exact two-pass GBP with one private scalar precision per site.

Run with DATA_ROOT set as in multi.py: python3 -Bu ports.py > ports.json
The latent prior is fitted on training rows only. Both observation streams
are simulated on held-out signals. The complete communication graph, the
local sensing rows, the prior and the active set are public. Each site sees
only its own measurements and its own realized scalar precision.

For any oriented cut A -> B, use a public orthonormal basis of the span of
the source-side precision directions v_i v_i.T. At inference time an
intermediate site decodes its incoming packets and re-encodes each cavity
in the outgoing edge coordinates. The reported lengths count the actual
floating-point values sent, without setup, headers or route discovery.
"""
from collections import Counter
from itertools import product
import json
import os
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from real_data import load


def svec(A):
    """Frobenius-isometric coordinates for a symmetric two by two matrix."""
    return np.array([A[0, 0], np.sqrt(2.) * A[0, 1], A[1, 1]])


def smat(x):
    return np.array([[x[0], x[1] / np.sqrt(2.)], [x[1] / np.sqrt(2.), x[2]]])


def ports(U, H, scenario):
    """Choose a public unit-norm row per site before drawing any observations."""
    a = []
    residual = 0.
    for i, (u, h) in enumerate(zip(U, H)):
        # T = C diag(1/H) U at baseline P=I. Then v = T.T a.
        T = u / (1. + h[:, None])
        if scenario == "raw":
            b = np.eye(len(h))[0]
        elif scenario == "engineered":
            target = np.eye(2)[i % 2]
            b, _, rank, _ = np.linalg.lstsq(T.T, target, rcond=None)
            if rank != 2:
                raise ValueError("canonical directions require full local rank")
            residual = max(residual, float(np.linalg.norm(T.T @ b - target)))
        else:
            raise ValueError("unknown port design")
        a.append(b / np.linalg.norm(b))
    if residual > 1e-10:
        raise ArithmeticError("unstable minimum-norm port fit")
    return a, residual


def bases(rows):
    """Small public cut table indexed by bit masks. No observation data."""
    n = len(rows)
    norms = np.linalg.norm(rows, axis=1)
    if not np.all(norms > 0):
        raise ValueError("all active sites must have a nonzero direction")
    unit = rows / norms[:, None]
    Q = {0: np.empty((0, 3))}
    smallest, discarded = 1., 0.
    for mask in range(1, 1 << n):
        A = unit[[i for i in range(n) if mask & (1 << i)]]
        _, sigma, Vt = np.linalg.svd(A, full_matrices=False)
        rel = sigma / sigma[0]
        rank = int(np.count_nonzero(rel > 1e-10))
        smallest = min(smallest, float(rel[rank - 1]))
        if rank < len(rel):
            discarded = max(discarded, float(rel[rank]))
        Q[mask] = Vt[:rank].copy()
    return Q, smallest, discarded


def components(n, Q):
    """Two elements belong together iff no rank-additive split separates them."""
    full = (1 << n) - 1
    splits = [m for m in range(1, full) if len(Q[m]) + len(Q[full ^ m]) == len(Q[full])]
    groups = {}
    for i in range(n):
        signature = tuple(bool(m & (1 << i)) for m in splits)
        groups.setdefault(signature, []).append(i)
    return list(groups.values())


def topologies(n, groups):
    hubs = [g[0] for g in groups]
    return {
        "path": [(i, i + 1) for i in range(n - 1)],
        "star": [(0, i) for i in range(1, n)],
        "component_star": ([(g[0], i) for g in groups for i in g[1:]]
                           + [(hubs[0], h) for h in hubs[1:]]),
    }


def schedule(n, tree):
    adj = [[] for _ in range(n)]
    for i, j in tree:
        adj[i].append(j)
        adj[j].append(i)
    order, parent = [0], {0: None}
    for i in order:
        for j in adj[i]:
            if j not in parent:
                order.append(j)
                parent[j] = i
    if len(tree) != n - 1 or len(order) != n:
        raise ValueError("invalid communication tree")
    full = (1 << n) - 1
    below = [1 << i for i in range(n)]
    masks = {}
    for i in order[:0:-1]:
        j = parent[i]
        masks[i, j] = below[i]
        masks[j, i] = full ^ below[i]
        below[j] |= below[i]
    up = [(i, parent[i]) for i in order[:0:-1]]
    return adj, up + [(j, i) for i, j in reversed(up)], masks


def tree_histogram(n, r, Q):
    """Independent exhaustive routing check via all labelled Prüfer words."""
    full = (1 << n) - 1
    costs = {m: 2 * r + len(Q[m]) + len(Q[m ^ full]) for m in Q}
    hist = Counter()
    for word in product(range(n), repeat=n - 2):
        degree = [1] * n
        for j in word:
            degree[j] += 1
        subtree = [1 << i for i in range(n)]
        traffic = 0
        for j in word:
            i = degree.index(1)
            traffic += costs[subtree[i]]
            subtree[j] |= subtree[i]
            degree[i] = 0
            degree[j] -= 1
        traffic += costs[subtree[degree.index(1)]]
        hist[traffic] += 1
    return dict(sorted(hist.items()))


class Site:
    """Static local Gaussian parameters and one optional sensing port."""

    def __init__(self, u, h, a):
        self.C = np.diag(h / (1. + h))
        self.T = u / (1. + h[:, None])
        self.K = u.T @ self.T
        self.a = a
        if a is not None:
            self.ca = self.C @ a
            self.v = self.T.T @ a
            self.direction = svec(np.outer(self.v, self.v))

    def local(self, h0, alpha, scalar):
        if self.a is None:
            return self.C @ h0, self.T, self.C, self.T.T @ h0, np.zeros(3)
        # Gaussian update, with scalar = a.T x + N(0, 1/alpha).
        beta = alpha / (1. + alpha * (self.a @ self.ca))
        h = h0 + (alpha * scalar) * self.a
        C = self.C - beta * np.outer(self.ca, self.ca)
        T = self.T - beta * np.outer(self.ca, self.v)
        return C @ h, T, C, T.T @ h, beta * self.direction


class Plan:
    def __init__(self, sites, tree, Q):
        self.sites = sites
        self.adj, self.arcs, masks = schedule(len(sites), tree)
        self.basis = {edge: Q[mask] for edge, mask in masks.items()}
        self.K0 = np.eye(2) + sum(site.K for site in sites)

    def solve(self, h0, alpha=None, scalar=None):
        local = []
        for i, site in enumerate(self.sites):
            local.append(site.local(h0[i], None if alpha is None else alpha[i],
                                    None if scalar is None else scalar[i]))
        wire = {}

        def combine(i, exclude):
            # No access to another site's likelihood, update scalar or data.
            f, g = local[i][3].copy(), local[i][4].copy()
            for j in self.adj[i]:
                if j != exclude:
                    packet = wire[j, i]
                    f += packet[:2]
                    g += self.basis[j, i].T @ packet[2:]
            return f, g

        for i, j in self.arcs:
            f, g = combine(i, j)
            wire[i, j] = np.concatenate((f, self.basis[i, j] @ g))
        means, blocks = [], []
        for i in range(len(local)):
            f, g = combine(i, None)
            Z = np.linalg.inv(self.K0 + smat(g))
            y, T, C = local[i][:3]
            means.append(y + T @ (Z @ f))
            blocks.append(C + T @ Z @ T.T)
        return np.concatenate(means), np.stack(blocks), wire


def reference(J0, h0, a=None, alpha=None, scalar=None):
    """Independent x-space dense solve, without latent factors or cut maps."""
    J, h = J0.copy(), h0.copy()
    d = h.shape[1]
    slices = [slice(i * d, (i + 1) * d) for i in range(len(h))]
    if a is not None:
        for i, block in enumerate(slices):
            J[block, block] += alpha[i] * np.outer(a[i], a[i])
            h[i] += alpha[i] * scalar[i] * a[i]
    C = np.linalg.inv(J)
    return C @ h.ravel(), np.stack([C[b, b] for b in slices])


def evaluate(plan, samples, targets, baseline=False):
    errors, mse, micros = [], [], []
    lengths = None
    for (x, h0, alpha, scalar_noise), (m, cov) in zip(samples, targets):
        if baseline:
            alpha, scalar = None, None
        else:
            scalar = scalar_noise + np.einsum("ij,ij->i", x, [s.a for s in plan.sites])
        start = perf_counter_ns()
        mean, blocks, wire = plan.solve(h0, alpha, scalar)
        micros.append((perf_counter_ns() - start) / 1000.)
        actual = {f"{i}->{j}": int(packet.size) for (i, j), packet in wire.items()}
        if lengths is not None and lengths != actual:
            raise ArithmeticError("unexpected change in payload")
        lengths = actual
        errors.append([np.max(np.abs(mean - m)), np.max(np.abs(blocks - cov))])
        mse.append(np.mean((mean - x.ravel()) ** 2))
    if not np.isfinite(errors).all() or np.max(errors) >= 1e-8:
        raise ArithmeticError(f"dense reference mismatch: {np.max(errors)}")
    return dict(traffic=sum(lengths.values()), payloads=lengths,
                mse=float(np.mean(mse)), median_us=float(np.median(micros)),
                mean_max_abs=float(np.max(errors, axis=0)[0]),
                covariance_max_abs=float(np.max(errors, axis=0)[1]))


def run(name, fold, root):
    X, _, test, meta = load(name, root, fold)
    dims = meta["dims"]
    n, d, r = len(dims), dims[0], 2
    if not all(k == d for k in dims):
        raise ValueError("this benchmark requires equal site dimensions")
    # Same two-factor fit as multi.py.
    eigen, vec = np.linalg.eigh(X.T @ X / len(X))
    U = vec[:, -2:] * np.sqrt(.9 * eigen[-2:])
    H = 1. - np.sum(U**2, axis=1)
    if np.min(H) <= .09:
        raise ValueError("invalid residual variance")
    J0 = np.linalg.inv(U @ U.T + np.diag(H)) + np.eye(len(H))
    U, H = np.split(U, n), np.split(H, n)
    if min(np.linalg.matrix_rank(u) for u in U) != r:
        raise ValueError("rank-deficient site")

    seed = 78200 + fold + (100 if name == "sarcos" else 0)
    rng = np.random.default_rng(seed)
    samples = []
    for j in rng.choice(len(test), size=32, replace=False):
        x = test[j].reshape(n, d)
        h0 = x + rng.standard_normal((n, d))
        alpha = rng.uniform(.3, 2., size=n)
        noise = rng.standard_normal(n) / np.sqrt(alpha)
        samples.append((x, h0, alpha, noise))

    # Common observation draws across all routes and both sensing scenarios.
    base_sites = [Site(u, h, None) for u, h in zip(U, H)]
    path = [(i, i + 1) for i in range(n - 1)]
    empty = {m: np.empty((0, 3)) for m in range(1 << n)}
    baseline = evaluate(Plan(base_sites, path, empty), samples,
                        [reference(J0, s[1]) for s in samples], baseline=True)
    if baseline["traffic"] != 2 * r * (n - 1):
        raise ArithmeticError("unexpected fixed-precision cost")
    scenarios = {}
    for scenario in ("raw", "engineered"):
        start = perf_counter_ns()
        a, residual = ports(U, H, scenario)
        sites = [Site(u, h, b) for u, h, b in zip(U, H, a)]
        Q, retained, discarded = bases(np.stack([site.direction for site in sites]))
        groups = components(n, Q)
        q = len(Q[(1 << n) - 1])
        trees = topologies(n, groups)
        # Replay the engineered two-hub tree on raw ports too. In the generic
        # single-component case the component-star itself is the ordinary star.
        parity = [list(range(k, n, 2)) for k in (0, 1)]
        if scenario == "raw" and groups != parity:
            trees["parity_control"] = topologies(n, parity)["component_star"]
        plans = {label: Plan(sites, tree, Q) for label, tree in trees.items()}
        setup_us = (perf_counter_ns() - start) / 1000.
        if scenario == "engineered" and (q != 2 or groups != parity):
            raise ArithmeticError("canonical port groups not recovered")
        # Here S is the full site set. Count every directed scalar transmission.
        bound = 2 * r * (n - 1) + (n - 1) * q + n - len(groups)
        hist = tree_histogram(n, r, Q)
        if min(hist) != bound or sum(hist.values()) != n ** (n - 2):
            raise ArithmeticError("complete-graph formula disagrees with enumeration")
        targets, direct_us = [], []
        for x, h0, alpha, noise in samples:
            scalar = noise + np.array([b @ xi for b, xi in zip(a, x)])
            start = perf_counter_ns()
            targets.append(reference(J0, h0, a, alpha, scalar))
            direct_us.append((perf_counter_ns() - start) / 1000.)
        results = {label: evaluate(plan, samples, targets) for label, plan in plans.items()}
        if results["component_star"]["traffic"] != bound:
            raise ArithmeticError("realized component-star traffic differs from theorem")
        for label, tree in trees.items():
            _, _, masks = schedule(n, tree)
            actual = results[label]["payloads"]
            if any(actual[f"{i}->{j}"] != r + len(Q[m]) for (i, j), m in masks.items()):
                raise ArithmeticError("wire length differs from directed cut rank")
        scenarios[scenario] = dict(q=q, components=groups, complete_optimum=bound,
            tree_count=sum(hist.values()), traffic_histogram=hist, trees=trees,
            port_fit_residual=residual, min_retained_relative_singular=retained,
            max_discarded_relative_singular=discarded, setup_all_routes_us=setup_us,
            direct_median_us=float(np.median(direct_us)), routes=results)
    return dict(data=name, fold=fold, seed=seed, n=n, r=r, sites=list(range(n)),
                rows=len(samples), baseline=baseline, scenarios=scenarios)


if __name__ == "__main__":
    data_root = Path(os.environ.get("DATA_ROOT", Path.home() / "sgx-171226/relay/private"))
    runs = [run(name, fold, data_root) for name, count in (("mfeat", 6), ("sarcos", 2))
            for fold in range(count)]
    print(json.dumps(dict(runs=runs), allow_nan=False, indent=2))
