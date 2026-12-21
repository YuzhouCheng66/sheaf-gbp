"""Finite-bit latent Gaussian GBP under nearly aligned site updates.

Run python3 -B spectral.py >spectral.json. A scalar site likelihood contributes
b_i to the linear term and I/8 + beta_i v_i v_i^T to the precision of z in R^2.
All v_i are public. The private box is |b_ij| <= 1 and 0 <= beta_i <= 1.
A standard normal prior and the public midpoint beta_i=1/2 enter only at
readout. The wire statistic uses svec(Q)=(Q00,sqrt(2) Q01,Q11).

In any orthogonal frame R the exact box image has coordinate half-widths
e_j = ||(R.T G_A)[j,:]||_1. Clip to this box before rounding. Clipping is
nonexpansive relative to the true subtree sum. Each rounded coordinate adds
at most delta, also when a narrow coordinate is dropped. Triangle inequality
charges one sqrt(5)*delta per edge on the directed paths to a receiver, i.e.
(n-1)*sqrt(5)*delta in total. This holds independently of all numerical rank
diagnostics. For lambda=1+n/8, the reported inverse and mean bounds follow from
the resolvent identity, ||Delta Q||_F <= eps, and ||sum b|| <= n sqrt(2).

Costs are fixed-length binary codes per scalar, including zero-bit constants.
Codebooks are public, independent of samples. No padding/setup is charged.
The optional line-forwarding cost assumes physical links 0--1--...--(n-1).
Rounds count synchronous unit-delay logical edges without capacity contention.
"""
import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_name] = "1"

import json
import math

import numpy as np


D, DRAWS, SEED = 5, 128, 63119
RTOLS = (1e-14, 1e-10, 1e-7, 1e-3)
SQRT2 = math.sqrt(2.)


def layouts(n):
    ids = list(range(n))
    grouped = ids[::2] + ids[1::2]

    def balanced(seq):
        if len(seq) < 2:
            return []
        m = len(seq)//2
        tree = []
        for branch in (seq[:m], seq[m+1:]):
            if branch:
                tree.append((seq[m], branch[len(branch)//2]))
                tree.extend(balanced(branch))
        return tree

    return {"interleaved_path": list(zip(ids, ids[1:])),
            "grouped_path": list(zip(grouped, grouped[1:])),
            "star": [(0, i) for i in range(1, n)],
            "balanced_grouped": balanced(grouped),
            "balanced_interleaved": [((i-1)//2, i) for i in range(1, n)]}


def schedule(n, edges):
    """Root at a center and enumerate both directed sides of every cut."""
    adj = [[] for _ in range(n)]
    for a, b in edges:
        adj[a].append(b)
        adj[b].append(a)

    def traverse(root):
        order, pa, depth = [root], {root: None}, {root: 0}
        for a in order:
            for b in adj[a]:
                if b not in pa:
                    order.append(b)
                    pa[b] = a
                    depth[b] = depth[a] + 1
        assert len(order) == n
        return order, pa, depth

    tip = traverse(0)[0][-1]
    seq, parent, height = traverse(tip)
    center, diam = seq[-1], height[seq[-1]]
    for _ in range(diam//2):
        center = parent[center]
    order, pa, depth = traverse(center)
    sub = [{i} for i in range(n)]
    cuts, children = {}, [[] for _ in range(n)]
    for i in reversed(order[1:]):
        j = pa[i]
        children[j].append(i)
        cuts[i, j] = sorted(sub[i])
        cuts[j, i] = sorted(set(order) - sub[i])
        sub[j].update(sub[i])
    meta = dict(diameter=diam, unit_rounds=diam, two_phase_rounds=2*max(depth.values()),
                max_degree=max(map(len, adj)), directed_packets=len(cuts))
    return (order, pa, children), cuts, meta


def generators(n, theta, jitter):
    # Distinct deterministic offsets within two clusters of directions.
    c, s = np.cos(theta*jitter), np.sin(theta*jitter)
    v = np.column_stack((c, s))
    v[1::2] = v[1::2, ::-1].copy()
    a, b = v.T
    return 0.5 * np.column_stack((a*a, SQRT2*a*b, b*b))


def frames(G, cuts, theta):
    """SVD of G_A is blockwise: the information block has Gram |A| I."""
    cache = {}
    ranks = {"analytic": 0, "numpy_default": 0}
    ranks.update({str(t): 0 for t in RTOLS})
    for edge, A in cuts.items():
        m, W = len(A), G[A].T
        U, sv, _ = np.linalg.svd(W, full_matrices=m < 3)
        # Three distinct rank-one lifts in Sym(2) are independent (Vandermonde).
        ranks["analytic"] += min(m, 3) if theta else len({i % 2 for i in A})
        ranks["numpy_default"] += int(np.sum(sv > max(W.shape)*np.finfo(float).eps*sv[0]))
        for t in RTOLS:
            ranks[str(t)] += int(np.sum(sv > t*sv[0]))
        R = np.eye(D)
        R[2:, 2:] = U
        # The universal coordinatewise radius uses |sqrt(2) v1 v2| <= 1/sqrt(2).
        ambient = m*np.array([1., 1., .5, .5/SQRT2, .5])
        fixed = np.r_[m, m, np.abs(W).sum(axis=1)]
        svd = np.r_[m, m, np.abs(U.T @ W).sum(axis=1)]
        cache[edge] = {"ambient": (np.eye(D), ambient), "fixed": (np.eye(D), fixed),
                       "svd": (R, svd)}
    return cache, ranks


def codebooks(cache, delta):
    schemes = {name: {} for name in ("ambient", "fixed", "svd", "best_frame")}
    for edge, options in cache.items():
        for name, (R, e) in options.items():
            keep = e > delta
            widths = np.ceil(np.log2(1 + e[keep]/delta)).astype(np.int64)
            levels_minus_one = (1 << widths) - 1
            if np.any(e[keep] > (1 + 1e-14)*delta*levels_minus_one):
                raise ArithmeticError("grid too coarse")
            schemes[name][edge] = (int(widths.sum()), R[:, keep], e[keep], levels_minus_one)
        schemes["best_frame"][edge] = min(schemes["fixed"][edge], schemes["svd"][edge],
                                           key=lambda entry: entry[0])
    return schemes


def posterior(y, base):
    """Two-dimensional posterior mean and covariance in Frobenius coordinates."""
    q = y[..., 2:] + base
    a, b, c = np.moveaxis(q, -1, 0)
    det = a*c - .5*b**2
    if np.any((det <= 0) | (a <= 0)):
        raise ArithmeticError("nonpositive decoded precision")
    C = np.stack((c, -b, a), axis=-1) / det[..., None]
    u, v = np.moveaxis(y[..., :2], -1, 0)
    mu = np.stack((c*u - b*v/SQRT2, a*v - b*u/SQRT2), axis=-1) / det[..., None]
    return mu, C


def replay(x, schedule_data, code, base, bounds):
    order, pa, children = schedule_data
    total = x.sum(axis=1)
    true_m, true_c = posterior(total, base)
    maxima = np.zeros(3)
    bits = hops = 0

    def send(i, j, value):
        nonlocal bits, hops
        cost, R, radius, top = code[i, j]
        bits += cost
        hops += cost*abs(i-j)
        unit = np.clip((value @ R) / radius, -1., 1.)
        # Independent integer words, including the endpoints 0 and top.
        words = np.rint(.5*(unit+1.)*top).astype(np.int64)
        return ((2.*words/top - 1.)*radius) @ R.T

    up, down = {}, {}
    for i in reversed(order[1:]):
        z = x[:, i].copy()
        for child in children[i]:
            z += up[child]
        up[i] = send(i, pa[i], z)
    for i in order:
        z = x[:, i].copy()
        if i in down:
            z += down[i]
        for child in children[i]:
            z += up[child]
        mu, cov = posterior(z, base)
        for k, error in enumerate((z-total, mu-true_m, cov-true_c)):
            maxima[k] = max(maxima[k], np.linalg.norm(error, axis=1).max())
        for child in children[i]:
            down[child] = send(i, child, z-up[child])

    if np.any(maxima > np.asarray(bounds) + 1e-11):
        raise AssertionError((maxima, bounds))
    return dict(bits=bits, bits_with_headers=bits+32*len(code),
                line_bit_hops=hops, max_natural_error=maxima[0],
                max_mean_error=maxima[1], max_cov_frobenius_error=maxima[2])


def main():
    output = dict(seed=SEED, random_draws=DRAWS, extra_box_corners=2,
                  r=2, packet_header_bits=32,
                  rank_statistic="sum of precision ranks over directed cuts",
                  bound_order=["natural_l2", "mean_l2", "covariance_frobenius"],
                  runs=[])
    for n in (32, 64):
        rng = np.random.default_rng(SEED+n)
        jitter = .5 + .5*(rng.permutation(n)+.5)/n
        # Same private draws across all methods, layouts and angles at each n.
        u = rng.uniform(-1., 1., (DRAWS+2, n, 3))
        u[-2], u[-1] = -1., 1.
        sched = {name: schedule(n, edges) for name, edges in layouts(n).items()}
        lam = 1+n/8
        for theta in (0., 1e-6, 1e-3, .1):
            G = generators(n, theta, jitter)
            x = np.concatenate((u[..., :2], u[..., 2:]*G), axis=2)
            base = np.array([lam, 0., lam]) + G.sum(axis=0)
            for name, (steps, cuts, meta) in sched.items():
                cache, ranks = frames(G, cuts, theta)
                row = dict(n=n, angle=theta, tree=name, topology=meta,
                           precision_rank_sums=ranks, trials=[])
                for eps in (1e-2, 1e-4):
                    delta = eps/((n-1)*math.sqrt(D))
                    bound = [eps, eps*(1+n*SQRT2/lam)/(lam-eps), eps/(lam*(lam-eps))]
                    trial = dict(eps=eps, delta=delta, bounds=bound, methods={})
                    for method, codes in codebooks(cache, delta).items():
                        trial["methods"][method] = replay(x, steps, codes, base, bound)
                    row["trials"].append(trial)
                output["runs"].append(row)
    print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
