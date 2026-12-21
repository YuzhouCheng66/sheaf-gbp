"""Synthetic full-block GBP on physical rectangular grids.

Run on one CPU with BLAS threads set to one:
    python3 -Bu physical.py > physical.json

Every host link costs one hop. The physical graph, prior and active set S
are public. Only i knows its information vector and (if active) its SPD
increment. Each site requires the full local posterior mean and covariance.
The latent model and each realization are identical across routing methods.

One charge model assumes that every site deterministically computes the route.
Another explicitly sends a bitmap of physical links from a controller over
the preinstalled fixed tree once per active-set block. This optional control
policy is not an information lower bound. Each frame has fresh h and Delta.
We charge a header on every directed delivery, without packet coalescing.
The cyclic-host coefficient is an asymptotic reference, not a finite-bit
guarantee or a measured cost. Timing is serial CPU time on the same host,
excluding physical transport. The centralized reference already has all data.
"""
from collections import Counter
from math import comb
from time import perf_counter_ns
import json

import numpy as np

import latent


SHAPES = ((4, 8), (8, 8), (8, 16))
RANKS = (4, 8)
SMALL = (2, 4, 8)
DRAWS = 6
FRAMES = 5
BLOCKS = (1, 128)
HEADER = 128
WORD = 64
SEED = 91320


def timed(fn):
    start = perf_counter_ns()
    result = fn()
    return result, (perf_counter_ns() - start) / 1e3


def grid(height, width):
    edges = []
    for i in range(height * width):
        if i % width:
            edges.append((i - 1, i))
        if i >= width:
            edges.append((i - width, i))
    return edges


def adjacency(n, edges):
    g = [[] for _ in range(n)]
    for i, j in edges:
        g[i].append(j)
        g[j].append(i)
    return [sorted(a) for a in g]


def distances(g, origin):
    d = [-1] * len(g)
    d[origin] = 0
    order = [origin]
    for i in order:
        for j in g[i]:
            if d[j] < 0:
                d[j] = d[i] + 1
                order.append(j)
    if len(order) != len(g):
        raise ValueError("disconnected graph")
    return d


def extend(g, roots, core=()):
    """Multi-source BFS retains all edges of a connected Steiner core."""
    tree = list(core)
    order = list(roots)
    seen = set(order)
    for i in order:
        for j in g[i]:
            if j not in seen:
                seen.add(j)
                order.append(j)
                tree.append((i, j))
    if len(tree) != len(g) - 1:
        raise ValueError("BFS forest did not produce a spanning tree")
    return tree


class Tree:
    def __init__(self, n, edges):
        self.edges = list(edges)
        if len(edges) != n - 1:
            raise ValueError("invalid number of tree edges")
        g = adjacency(n, edges)
        a = int(np.argmax(distances(g, 0)))
        da = distances(g, a)
        b = int(np.argmax(da))
        db = distances(g, b)
        self.diameter = da[b]
        self.center = min(range(n), key=lambda x: max(da[x], db[x]))
        self.radius = max(da[self.center], db[self.center])
        order, parent = [0], {0: None}
        for i in order:
            for j in g[i]:
                if j not in parent:
                    parent[j] = i
                    order.append(j)
        below = [1 << i for i in range(n)]
        for i in order[:0:-1]:
            below[parent[i]] |= below[i]
        self.cuts = below[1:]

    def span(self, mask):
        return sum(bool(mask & a) and bool(mask & ~a) for a in self.cuts)

    def fixed_score(self):
        # Exact expectation under a uniformly sampled k-subset. This score
        # uses only the workload law, never a realized terminal set.
        n = len(self.cuts) + 1
        sizes = [a.bit_count() for a in self.cuts]
        return sum(1. - (comb(m, k) + comb(n - m, k)) / comb(n, k)
                   for k in SMALL for m in sizes) / len(SMALL)


class Host:
    """Reusable physical network and fixed alternatives, independent of S."""
    def __init__(self, shape):
        self.n = n = shape[0] * shape[1]
        self.links = grid(*shape)
        self.g = g = adjacency(n, self.links)
        self.dist = dist = np.array([distances(g, i) for i in range(n)], dtype=int)
        ecc = dist.max(axis=1)
        self.center = int(ecc.argmin())
        self.bfs = [Tree(n, extend(g, [i])) for i in range(n)]

        # A minimum-diameter spanning tree is centered on a vertex or an edge.
        # Optimize expected active-span length among BFS ties at optimal centers.
        centers = [(2 * int(ecc[i]), (i,)) for i in range(n)]
        centers += [(1 + 2 * int(np.minimum(dist[i], dist[j]).max()), (i, j))
                    for i, j in self.links]
        self.min_diameter = min(d for d, _ in centers)
        rng = np.random.default_rng(SEED + n)
        orders = [g, [neigh[::-1] for neigh in g]]
        orders.extend([[rng.permutation(neigh).tolist() for neigh in g] for _ in range(8)])
        choices = []
        for bound, roots in centers:
            if bound != self.min_diameter:
                continue
            core = [roots] if len(roots) == 2 else []
            for order in orders:
                for starts in (roots, roots[::-1]) if core else (roots,):
                    choices.append(Tree(n, extend(order, starts, core)))
        self.fixed = min(choices, key=lambda t: t.fixed_score())
        self.fixed_candidates = len(choices)
        if self.fixed.diameter != self.min_diameter:
            raise AssertionError("failed minimum diameter check")

    def steiner(self, terminals):
        """Dreyfus-Wagner subset DP, unit edge costs and exact traceback."""
        if len(terminals) == self.n:
            return self.fixed, self.n - 1
        D, g = self.dist, self.g
        k, n = len(terminals), self.n
        total = 1 << k
        opt = np.zeros((total, n), dtype=int)
        join, move = np.zeros_like(opt), np.zeros_like(opt)
        for mask in range(1, total):
            bit = mask & -mask
            if mask == bit:
                opt[mask] = D[terminals[bit.bit_length() - 1]]
                continue
            # Every unordered bipartition has exactly one side containing bit.
            parts = []
            u = (mask - 1) & mask
            while u:
                if u & bit:
                    parts.append(u)
                u = (u - 1) & mask
            sides = np.array(parts)
            merges = opt[sides] + opt[sides ^ mask]
            join[mask] = sides[merges.argmin(axis=0)]
            via = D + merges.min(axis=0)[None, :]
            move[mask] = via.argmin(axis=1)
            opt[mask] = via.min(axis=1)

        core = set()

        def trace(mask, i):
            single = mask & (mask - 1) == 0
            j = terminals[mask.bit_length() - 1] if single else int(move[mask, i])
            while i != j:
                nxt = next(v for v in g[i] if D[v, j] == D[i, j] - 1)
                core.add(tuple(sorted((i, nxt))))
                i = nxt
            if not single:
                split = int(join[mask, j])
                trace(split, j)
                trace(mask ^ split, j)

        trace(total - 1, int(opt[-1].argmin()))
        cost = int(opt[-1].min())
        roots = sorted({i for edge in core for i in edge})
        if len(core) != cost or len(roots) != cost + 1 or not set(terminals) <= set(roots):
            raise ArithmeticError("Steiner traceback failed")
        tree = Tree(n, extend(g, roots, sorted(core)))
        return tree, cost

    def routes(self, terminals):
        mask = sum(1 << i for i in terminals)
        (best, length), search_us = timed(lambda: self.steiner(terminals))
        if best.span(mask) != length:
            raise ArithmeticError("BFS changed the minimum terminal span")
        def select_root():
            return min(terminals, key=lambda i: (self.bfs[i].span(mask),
                                                 self.bfs[i].diameter, i))
        root, root_us = timed(select_root)
        trees = {"steiner": best, "fixed": self.fixed, "center_bfs": self.bfs[self.center],
                 "best_active": self.bfs[root], "full": self.fixed}
        physical = set(self.links)
        for tree in trees.values():
            if any(tuple(sorted(e)) not in physical for e in tree.edges):
                raise ArithmeticError("attempted a nonphysical edge")
            if tree.span(mask) < length:
                raise ArithmeticError("Steiner cost exceeded a feasible competitor")
        return trees, mask, length, search_us, root, root_us


class Model:
    """Independent small-matrix reference with batched active-site updates."""
    def __init__(self, n, r):
        self.n, self.r, self.d = n, r, r + 2
        rng = np.random.default_rng(SEED + n * 103 + r)
        U, _ = np.linalg.qr(rng.normal(size=(n, self.d, r)))
        self.U = U * rng.uniform(.55, 1.2, (n, 1, r))
        self.H = rng.uniform(.4, 1.2, (n, self.d))
        self.P = np.tile(np.eye(self.d), (n, 1, 1))
        self.A = self.U / self.H[:, :, None]
        self.prec = self.P + self.P / self.H[:, :, None]
        self.C = np.linalg.inv(self.prec)
        self.T = self.C @ self.A
        self.K = np.eye(r) + (self.A.transpose(0, 2, 1) @ (self.U - self.T)).sum(axis=0)
        self.min_singular = float(np.linalg.svd(self.T, compute_uv=False).min())
        if self.min_singular <= 1e-8:
            raise ArithmeticError("noninjective local readout")

    def sample(self, active, rng):
        z = rng.normal(size=self.r)
        x = self.U @ z + np.sqrt(self.H) * rng.normal(size=self.H.shape)
        L = rng.normal(size=(len(active), self.d, self.d))
        update = .15 * np.eye(self.d) + L @ L.transpose(0, 2, 1) / self.d
        likelihood = self.P.copy()
        likelihood[active] += update
        h = (likelihood @ x[..., None] +
             np.linalg.cholesky(likelihood) @ rng.normal(size=(self.n, self.d, 1)))
        return x, h[..., 0], update

    def direct(self, h, active, update):
        # Independent Woodbury/Schur computation. No n*d square matrix.
        C, T = self.C.copy(), self.T.copy()
        C[active] = np.linalg.inv(self.prec[active] + update)
        T[active] = C[active] @ self.A[active]
        K = self.K + (self.A[active].transpose(0, 2, 1) @
                      (self.T[active] - T[active])).sum(axis=0)
        Z = np.linalg.inv(K)
        f = np.einsum("ndr,nd->r", T, h)
        mean = (C @ h[..., None])[..., 0] + T @ (Z @ f)
        cov = C + (T @ Z) @ T.transpose(0, 2, 1)
        return mean, cov, T


class Solver:
    """Root the two passes at a center by permuting site labels at setup."""
    def __init__(self, model, tree, active):
        n = model.n
        self.order = np.array([tree.center] + [i for i in range(n) if i != tree.center])
        self.inverse = np.argsort(self.order)
        self.active = self.inverse[active].tolist()
        edges = [(int(self.inverse[i]), int(self.inverse[j])) for i, j in tree.edges]
        self.obj = latent.prepare(model.U[self.order], model.H[self.order],
                                  model.P[self.order], edges, self.active)

    def execute(self, h, update, mode):
        fields = h[self.order]
        delta = dict(zip(self.active, update))
        (m, C, packets), us = timed(lambda: self.obj.solve(fields, delta, mode))
        return np.asarray(m)[self.inverse], np.asarray(C)[self.inverse], packets, us


def account(host, tree, scalars, fixed_scalars, reconfigure):
    """A single data packet per arc. An optional control packet per tree edge."""
    e = host.n - 1
    data_bits = WORD * scalars + 2 * e * HEADER
    fixed_bits = WORD * fixed_scalars + 2 * e * HEADER
    control = e * (HEADER + len(host.links)) if reconfigure else 0
    startup = host.fixed.radius if reconfigure else 0
    advantage = fixed_bits - data_bits
    blocks = {}
    for frames in BLOCKS:
        block_bits = frames * data_bits + control
        blocks[str(frames)] = dict(total_bits=block_bits, bits_per_frame=block_bits / frames,
            saving_vs_fixed=1. - block_bits / (frames * fixed_bits),
            rounds_per_frame=2 * tree.radius + startup / frames)
    return dict(payload_bits=WORD * scalars, data_header_bits=2 * e * HEADER,
                public_route_bits_per_frame=data_bits,
                public_route_saving_vs_fixed=1. - data_bits / fixed_bits,
                explicit_control_bits_per_block=control, control_rounds=startup,
                first_strict_saving_block=(control // advantage + 1 if advantage > 0 else None),
                explicit=blocks)


def evaluate(host, model, active, draw, seed):
    n, r, k = host.n, model.r, len(active)
    tau = r * (r + 1) // 2
    trees, mask, length, search, root, search_root = host.routes(active)
    cyclic = 2 * r * (n - 1) + (n + k - 2) * tau
    costs = {key: 2 * r * (n - 1) + tau * (n - 1 + tree.span(mask))
             for key, tree in trees.items()}
    costs["full"] = 2 * (r + tau) * (n - 1)
    if costs["steiner"] != cyclic + (length - k + 1) * tau:
        raise ArithmeticError("wrong excess above cyclic coefficient")
    if k == n and any(cost != cyclic for cost in costs.values()):
        raise ArithmeticError("all-active boundary failed")
    solvers, setup = {}, {}
    for key, tree in trees.items():
        solvers[key], setup[key] = timed(lambda: Solver(model, tree, active))

    rng = np.random.default_rng(seed)
    times = {key: [] for key in trees}
    errors = {key: [] for key in trees}
    hist, direct_us, mse = {}, [], []
    smallest = model.min_singular
    for t in range(FRAMES + 1):
        x, h, update = model.sample(active, rng)
        (mean, cov, T), us = timed(lambda: model.direct(h, active, update))
        smallest = min(smallest, float(np.linalg.svd(T[active], compute_uv=False).min()))
        if t:
            direct_us.append(us)
            mse.append(float(np.mean((mean - x)**2)))
        # Rotate execution order. The first frame only warms the CPU paths.
        keys = list(trees)
        for key in keys[t % len(keys):] + keys[:t % len(keys)]:
            mode = "full" if key == "full" else "compressed"
            m, C, packets, us = solvers[key].execute(h, update, mode)
            if t:
                times[key].append(us)
            err = [np.max(np.abs(m - mean)), np.max(np.abs(C - cov))]
            if not np.isfinite(err).all() or max(err) > 1e-8:
                raise ArithmeticError(f"posterior mismatch {key}: {err}")
            errors[key].append(err)
            counts = Counter(int(p.size) for p in packets.values())
            if (len(packets) != 2 * (n - 1) or not set(counts) <= {r, r + tau}
                    or sum(q * count for q, count in counts.items()) != costs[key]
                    or any(p.dtype != np.float64 or p.ndim != 1 for p in packets.values())):
                raise ArithmeticError("wrong number, type or length of packets")
            if key in hist and hist[key] != counts:
                raise ArithmeticError("unexpected traffic change")
            hist[key] = dict(sorted(counts.items()))
    if smallest <= 1e-8:
        raise ArithmeticError("rank loss at an updated site")

    results = {}
    for key, tree in trees.items():
        dynamic = key in ("steiner", "best_active") and k < n
        actual = sum(q * count for q, count in hist[key].items())
        results[key] = dict(scalars=actual, packet_length_counts=hist[key],
            terminal_span=tree.span(mask), diameter=tree.diameter, two_pass_rounds=2 * tree.radius,
            compile_us=setup[key], median_us=float(np.median(times[key])),
            mean_max_abs=float(np.max(errors[key], axis=0)[0]),
            covariance_max_abs=float(np.max(errors[key], axis=0)[1]),
            **account(host, tree, actual, costs["fixed"], dynamic))
    return dict(n=n, r=r, d=model.d, tau=tau, k=k, draw=draw, active=active, seed=seed,
                minimum_site_singular=smallest, cyclic_lower_coefficient=cyclic,
                steiner_length=length, steiner_search_us=search, best_active_root=root,
                root_selection_us=search_root, direct_median_us=float(np.median(direct_us)),
                posterior_mse=float(np.mean(mse)), routes=results)


def summary(runs):
    """Mean paired fractional savings across uniformly drawn terminal sets."""
    out = []
    for n in sorted({x["n"] for x in runs}):
        for r in RANKS:
            for k in (*SMALL, n):
                sub = [x for x in runs if (x["n"], x["r"], x["k"]) == (n, r, k)]
                ref = [x["routes"]["fixed"]["scalars"] for x in sub]
                plans = [x["routes"]["steiner"] for x in sub]
                def avg(vals):
                    return float(np.mean(vals))
                row = dict(n=n, r=r, k=k, draws=len(sub),
                    payload=avg([1. - p["scalars"] / f for p, f in zip(plans, ref)]),
                    with_headers=avg([p["public_route_saving_vs_fixed"] for p in plans]),
                    extra_two_pass_rounds=avg([p["two_pass_rounds"] - x["routes"]["fixed"]["two_pass_rounds"]
                                               for p, x in zip(plans, sub)]))
                for b in BLOCKS:
                    fracs = [p["explicit"][str(b)]["saving_vs_fixed"] for p in plans]
                    row[f"explicit_{b}_saving"] = avg(fracs)
                    row[f"explicit_{b}_wins"] = sum(v > 0 for v in fracs)
                out.append(row)
    return out


def main():
    hosts, runs = [], []
    for shape in SHAPES:
        host, prep = timed(lambda: Host(shape))
        n = host.n
        hosts.append(dict(shape=shape, n=n, links=len(host.links), setup_us=prep,
                          center=host.center, fixed_diameter=host.fixed.diameter,
                          fixed_candidates=host.fixed_candidates, fixed_edges=host.fixed.edges))
        rng = np.random.default_rng(SEED + 7 * n)
        groups = [(k, j, sorted(rng.choice(n, k, replace=False).tolist()))
                  for k in SMALL for j in range(DRAWS)]
        groups.append((n, 0, list(range(n))))
        for r in RANKS:
            model = Model(n, r)
            for k, j, active in groups:
                seed = SEED + 1000000 * n + 10000 * r + 10 * k + j
                runs.append(evaluate(host, model, active, j, seed))
    report = dict(seed=SEED, frames_timed=FRAMES, frames_warmup=1,
        metadata=dict(links="four-neighbor grids, no wrap, equal edge costs",
            latent="standard Gaussian, d=r+2, QR loadings scaled .55 to 1.2, diagonal H .4 to 1.2",
            likelihood="P=I, independent .15 I + G G.T/d at every active site, fresh each frame",
            draws="uniform active subsets without replacement within each draw, identical across ranks",
            request="full mean and covariance at every site",
            fixed="minimum diameter, smallest mean expected span over tested BFS ties for k=2,4,8",
            best_active="min span then min diameter among one cached BFS tree per active root",
            steiner="exact unit-cost subset DP, multi-source BFS extension, fixed tree if all active",
            full="uncompressed likelihood on fixed tree",
            cyclic="asymptotic high-resolution coefficient only, not a finite-bit bound",
            word_bits=WORD, header_bits=HEADER, control="public S, optional one host-edge bitmap plus header per link of fixed tree per changing route block",
            rounds="strict two passes at tree center, unlimited parallel links, no packet contention",
            amortization="block sizes 1 and 128 are accounting scenarios, not numbers of frames timed",
            timing="single CPU serial inference, no transport, separate setup and vectorized centralized reference"),
        hosts=hosts, steiner_vs_fixed=summary(runs), runs=runs)
    print(json.dumps(report, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
