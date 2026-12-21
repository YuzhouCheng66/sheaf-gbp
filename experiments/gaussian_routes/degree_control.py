"""Synthetic, exhaustive scalar-sensor checks for exact Gaussian tree BP.

Run 'python3 -B selection.py' next to optree.py. Writes one JSON document.
Sites have a public baseline likelihood with arbitrary private information h_i.
An acquired scalar observation v_i^T x_i + noise also has private precision
alpha_i. Payload must work for every alpha in a product of positive open
intervals, with exogenous precisions (independent of latent state and noise).
The numerical design objective averages two specified deterministic scenarios.
It is NOT an estimate of a continuous-law expectation. The code never assumes
that the two scenarios exhaust the possible values when sizing packets.

z ~ N(0,I), U=(65/64)I, H=P=I/8. After the baseline, x_i | z,h_i has
covariance c I, c=8/65, and derivative I in z. The local z likelihood has
baseline precision k I, k=65/512. Thus G0=g I, g=1/(1+n k). Adding a sensor
contributes beta_i W_i, W_i=v_i v_i^T, beta_i=1/(1/alpha_i+c ||v_i||^2).
The design parameter strength_i is g beta_i ||v_i||^2 at scenario scale 1.

On side A of a cut the variable precision lies in span{W_i: i in A & S},
of dimension q(A & S), and attains a relatively open set therein. Its
information vector varies freely in R^r. Each receiver with fixed local
data can recover the global latent mean and covariance from its full local
marginals (the conditional map is invertible). Continuous exact interactive
transcripts thus need r+q(A & S) reals in this direction. The edge-specific
basis packets implemented below attain the bound in both directions.

Let p=q(S), and let h count the connected components of the vector matroid
of nonzero W_i selected in S. A cut costs p extra coordinates beyond the two
information vectors, plus the dimension of the intersection of the spans.
The intersection is nonzero iff the cut splits a component. Such edges must
connect all sites of each component, requiring at least |S|-h edges. Connect
each component as a star, then link the stars and unused vertices as a tree.
Each split costs exactly one additional coordinate. Hence the optimum extra
payload is (n-1)p+|S|-h on a complete graph.

If a new lift is independent it costs n-1. Otherwise the increase equals the
number of component subspaces touched by its unique direct-sum decomposition:
those components merge with the new site. Old components can only merge as
the set grows. This gives monotonicity and diminishing marginal costs.

For a rank-p independent basis and a partition of it into h blocks, admit
only lifts lying in one block's span. Any superset of this basis using such
lifts has >= h components. A size cap min(K,b-(n-1)p+h) suffices. Every
feasible set occurs in at least one such family by partitioning one basis
according to the set's true components. Logdet gains are monotone submodular
by the determinant lemma and inverse monotonicity, also after averaging.
Starting greedy from each basis gives at least 1-1/e of the optimal gain.
This is small-rank enumeration, up to sum_p binom(n,p) Bell(p) families.
"""
import json
import math
from functools import lru_cache
from itertools import combinations
from time import perf_counter_ns

import numpy as np

from optree import optimize, tree_cost


C0 = 8 / 65
K0 = 65 / 512
SCALES = (0.5, 1.5)
TOL = 1e-10


def check(ok, *detail):
    if not ok:
        raise AssertionError(detail)


def sites(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


def rank_exact(rows):
    """Fraction-free elimination on integer lifts, no numerical tolerance."""
    pivots = {}
    for row in rows:
        x = list(row)
        for i in range(len(x)):
            a = x[i]
            if not a:
                continue
            if i not in pivots:
                pivots[i] = x
                break
            y = pivots[i]
            x = [y[i]*u - a*v for u, v in zip(x, y)]
    return len(pivots)


def basis(mask, q):
    chosen = 0
    for i in sites(mask):
        candidate = chosen | (1 << i)
        if q[candidate] > q[chosen]:
            chosen = candidate
    return chosen


def components(mask, q):
    """Merge the fundamental circuits of each nonbasis element."""
    base = basis(mask, q)
    blocks = [1 << i for i in sites(base)]
    for j in sites(mask ^ base):
        support = 1 << j
        for i in sites(base):
            if q[(base ^ (1 << i)) | (1 << j)] == q[base]:
                support |= 1 << i
        keep = []
        for block in blocks:
            if block & support:
                support |= block
            else:
                keep.append(block)
        blocks = keep + [support]
    return tuple(sorted(blocks))


def component_tree(n, blocks):
    """Star per component, then link centers and all other sites in a path."""
    edges, roots = [], []
    missing = (1 << n) - 1
    for block in blocks:
        head, *tail = sites(block)
        edges.extend((head, i) for i in tail)
        roots.append(head)
        missing ^= block
    roots.extend(sites(missing))
    return edges + list(zip(roots, roots[1:]))


def cut_sides(n, edges):
    """Public side masks from the undirected tree, independent of sensor data."""
    adj = [[] for _ in range(n)]
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)

    @lru_cache(None)
    def side(i, j):
        return (1 << i) | sum(side(u, i) for u in adj[i] if u != j)

    masks = {(i, j): side(i, j) for i in range(n) for j in adj[i]}
    return adj, masks


def tree_extra(q, active, sides):
    return sum(q[a & active] for a in sides.values())


def partitions(mask):
    if not mask:
        yield ()
        return
    bit = mask & -mask
    for rest in partitions(mask ^ bit):
        yield (bit,) + rest
        for j in range(len(rest)):
            yield rest[:j] + (rest[j] | bit,) + rest[j+1:]


def families(full, q):
    for b in range(1, full + 1):
        if q[b] != b.bit_count():
            continue
        for blocks in partitions(b):
            pool = 0
            for i in sites(full ^ b):
                bit = 1 << i
                if any(q[a | bit] == q[a] for a in blocks):
                    pool |= bit
            yield b, len(blocks), pool


def greedy(start, pool, limit, gain, price=None, budget=None):
    # At a fixed prefix, maximizing the next total is maximizing the increment.
    chosen = start
    while chosen.bit_count() < limit:
        candidates = (chosen | (1 << i) for i in sites(pool & ~chosen))
        nxt = max((m for m in candidates if price is None or price[m] <= budget),
                  key=lambda m: (gain[m], -m), default=None)
        if nxt is None:
            break
        chosen = nxt
    return chosen


def partition_greedy(n, K, b, gain, families_table):
    best = 0
    for base, h, pool in families_table:
        p = base.bit_count()
        limit = min(K, b - (n - 1)*p + h)
        if p <= limit:
            candidate = greedy(base, pool, limit, gain)
            if (gain[candidate], -candidate) > (gain[best], -best):
                best = candidate
    return best


def exact(K, budget, price, gain):
    return max((m for m in range(len(gain))
                if m.bit_count() <= K and (price is None or price[m] <= budget)),
               key=lambda m: (gain[m], -m))


def design_values(v, strengths):
    """Two equiprobable scenarios, exact enumeration, floating logdet in nats."""
    n, r = v.shape
    full = (1 << n) - 1
    g = 1 / (1 + n*K0)
    W = v[:, :, None] * v[:, None, :]
    gains, scenarios = [], []
    for scale in SCALES:
        norms = (v*v).sum(axis=1)
        beta = scale * np.asarray(strengths) / (g * norms)
        check(np.all(1 / beta > C0*norms), "inadmissible strength")
        alpha = 1 / (1 / beta - C0*norms)
        scenarios.append(alpha)
        increments = g * beta[:, None, None] * W
        info = np.zeros((1 << n, r, r))
        info[0] = np.eye(r)
        for mask in range(1, full + 1):
            bit = mask & -mask
            info[mask] = info[mask ^ bit] + increments[bit.bit_length()-1]
        sign, logdet = np.linalg.slogdet(info)
        check(np.all(sign > 0), "nonpositive determinant")
        gains.append(logdet / 2)
    return np.mean(gains, axis=0).tolist(), scenarios


def check_bp(v, active, edges, alpha, q):
    """Real edge packets vs dense inverse of the joint (z,x_0,...,x_{n-1})."""
    n, r = v.shape
    adj, sides = cut_sides(n, edges)
    eye = np.eye(r)
    U = (65 / 64) * eye
    rng = np.random.default_rng(713 + n)
    h = rng.normal(size=(n, r))
    y = rng.normal(size=n)
    P = np.tile(eye / 8, (n, 1, 1))
    W = v[:, :, None] * v[:, None, :]
    for i in sites(active):
        P[i] += alpha[i] * W[i]
        h[i] += alpha[i] * y[i] * v[i]

    J = np.zeros(((n+1)*r, (n+1)*r))
    J[:r, :r] = eye + n * (U.T @ (8 * U))
    local = []
    for i in range(n):
        sl = slice((i+1)*r, (i+2)*r)
        J[sl, sl] = 8 * eye + P[i]
        J[:r, sl] = -8 * U.T
        J[sl, :r] = -8 * U
        Ci = np.linalg.inv(8 * eye + P[i])
        Bi = Ci @ (8 * U)
        Ki = U.T @ (8 * eye - 64 * Ci) @ U
        local.append((Ci, Bi, Bi.T @ h[i], Ki - K0 * eye))
    ref_cov = np.linalg.inv(J)
    ref_mean = ref_cov @ np.concatenate((np.zeros(r), h.ravel()))
    ref_gain = -0.5 * np.linalg.slogdet(ref_cov[:r, :r] * (1+n*K0))[1]

    # Public orthonormal edge bases. Rank and basis membership come from
    # exact integer elimination, not a threshold on the floating spectrum.
    maps = {}
    for edge, side in sides.items():
        chosen = list(sites(basis(active & side, q)))
        cols = W[chosen].reshape(len(chosen), r*r).T
        maps[edge] = np.linalg.qr(cols, mode="reduced")[0]
        check(maps[edge].shape[1] == q[active & side], "wrong width")

    def collect(i, exclude):
        f, delta = local[i][2].copy(), local[i][3].copy()
        for j in adj[i]:
            if j == exclude:
                continue
            wire = send(j, i)
            f += wire[:r]
            delta += (maps[j, i] @ wire[r:]).reshape(r, r)
        return f, delta

    @lru_cache(None)
    def send(i, j):
        f, delta = collect(i, j)
        return np.concatenate((f, maps[i, j].T @ delta.ravel()))

    maxerr = 0.
    for i in range(n):
        f, delta = collect(i, None)
        G = np.linalg.inv((1+n*K0)*eye + delta)
        Ci, Bi = local[i][:2]
        mean = Ci @ h[i] + Bi @ (G @ f)
        cov = Ci + Bi @ G @ Bi.T
        sl = slice((i+1)*r, (i+2)*r)
        maxerr = max(maxerr, float(np.max(np.abs(mean - ref_mean[sl]))),
                     float(np.max(np.abs(cov - ref_cov[sl, sl]))))
    payload = sum(len(send(i, j)) for i, j in maps)
    check(payload == 2*r*(n-1) + tree_extra(q, active, sides), "payload")
    check(maxerr < TOL, "local posterior mismatch", maxerr)
    send.cache_clear()
    return maxerr, float(ref_gain)


def audit_costs(n, q, gain, path, scenarios, v):
    """Check every selection, using a tree DP independent of the formula."""
    full = (1 << n) - 1
    path_sides = cut_sides(n, path)[1]
    costs, fixed, components_by_set = [], [], []
    err, gain_err = 0., 0.
    for S in range(full + 1):
        blocks = components(S, q)
        components_by_set.append(blocks)
        value = (n-1) * q[S] + S.bit_count() - len(blocks)
        costs.append(value)
        fixed.append(tree_extra(q, S, path_sides))
        cut = {a: q[a & S] + q[(full ^ a) & S] for a in range(1, full)}
        opt, edges = optimize(n, 0, cut)
        check(opt == value == tree_cost(n, 0, cut, edges), "DP vs formula", S)
        tree = component_tree(n, blocks)
        check(tree_extra(q, S, cut_sides(n, tree)[1]) == value, "star witness", S)
        actual = []
        for alpha in scenarios:
            deviation, z_gain = check_bp(v, S, tree, alpha, q)
            err = max(err, deviation)
            actual.append(z_gain)
        gain_err = max(gain_err, abs(gain[S] - sum(actual) / len(actual)))
    check(gain_err < TOL, "expected logdet vs dense precision", gain_err)

    marginal_count = diamond_count = 0
    for S, groups in enumerate(components_by_set):
        for i in sites(full ^ S):
            new = S | (1 << i)
            touched = sum(q[(S ^ c) | (1 << i)] > q[S ^ c] for c in groups)
            delta = n-1 if q[new] > q[S] else touched
            check(costs[new] - costs[S] == delta, "marginal", S, i)
            check(delta >= 0 and gain[new] >= gain[S] - TOL, "monotonicity")
            marginal_count += 1
        for i, j in combinations(sites(full ^ S), 2):
            a, b = S | (1 << i), S | (1 << j)
            check(costs[a]+costs[b] >= costs[S]+costs[a | b], "cost submodularity")
            check(gain[a]+gain[b]+TOL >= gain[S]+gain[a | b], "gain submodularity")
            diamond_count += 1
    return costs, fixed, {
        "selections_dp_vs_formula": len(costs),
        "posterior_checks": len(costs)*len(scenarios),
        "max_posterior_abs_error": err, "max_design_logdet_abs_error": gain_err,
        "marginals_checked": marginal_count, "submodularity_diamonds": diamond_count,
        "full_components": [list(sites(c)) for c in components_by_set[-1]],
        "subsets_improved_by_rewiring": sum(a < b for a, b in zip(costs, fixed)),
    }


def sweep(n, r, q, gain, costs, fixed, show):
    """Common exact oracles for pricing and utility, no wall-time speed claims."""
    t = perf_counter_ns()
    fam = list(families((1 << n)-1, q))
    family_ns = perf_counter_ns()-t
    full = (1 << n)-1
    solvers = {
        "joint_oracle": lambda k, b: exact(k, b, costs, gain),
        "path_oracle": lambda k, b: exact(k, b, fixed, gain),
        "partition_greedy": lambda k, b: partition_greedy(n, k, b, gain, fam),
        "incremental_greedy": lambda k, b: greedy(0, full, k, gain, costs, b),
        "no_payload_cap": lambda k, b: exact(k, b, None, gain),
    }
    grid = [(k, b) for k in range(1, n+1) for b in range(fixed[-1]+1)]
    answers, elapsed = {}, {}
    for name, method in solvers.items():
        start = perf_counter_ns()
        answers[name] = [method(k, b) for k, b in grid]
        elapsed[name] = (perf_counter_ns()-start) / (1000 * len(grid))
    positive, min_ratio, losses = 0, dict.fromkeys(solvers, 1.), dict.fromkeys(solvers, 0)
    rows = []
    for j, (k, b) in enumerate(grid):
        opt = gain[answers["joint_oracle"][j]]
        positive += int(opt > TOL)
        row = {"K": k, "extra_budget": b, "total_budget": 2*r*(n-1)+b}
        for name in solvers:
            choice = answers[name][j]
            amount = (fixed if name == "path_oracle" else costs)[choice]
            feasible = amount <= b and choice.bit_count() <= k
            f = gain[choice]
            check(choice.bit_count() <= k, "query budget")
            if name != "no_payload_cap":
                check(feasible and f <= opt + TOL, "feasibility", name)
                if opt > TOL:
                    min_ratio[name] = min(min_ratio[name], f/opt)
                losses[name] += int(f < opt - TOL)
            else:
                losses[name] += int(not feasible)
                check(f + TOL >= opt, "reference")
            if name == "partition_greedy":
                check(f + TOL >= (1 - 1/math.e)*opt, "approximation")
            if (k, b) in show:
                row[name] = {"sites": list(sites(choice)), "gain_nats": f,
                             "extra_used": amount, "feasible": feasible}
        if (k, b) in show:
            rows.append(row)
    del min_ratio["no_payload_cap"]
    infeasible = losses.pop("no_payload_cap")
    return {
        "budget_grid_size": len(grid), "positive_optima": positive,
        "grid": {"K": [1, n], "extra_budget": [0, fixed[-1]]},
        "unconstrained_exceeds_budget_count": infeasible,
        "below_joint_optimum_count": losses, "minimum_ratio_to_positive_optimum": min_ratio,
        "partition_families": len(fam), "partition_setup_us": family_ns/1000,
        "mean_search_us_per_grid_point": elapsed, "selected_examples": rows,
    }


def fixture(name, directions, strengths, show):
    n, r = len(directions), len(directions[0])
    v = np.asarray(directions, dtype=float)
    full = (1 << n)-1
    path = [(i, i+1) for i in range(n-1)]
    start = perf_counter_ns()
    lifted = [tuple(x*y for j, x in enumerate(row) for y in row[j:])
              for row in directions]
    q = [rank_exact(lifted[i] for i in sites(m)) for m in range(full+1)]
    gain, scenarios = design_values(v, strengths)
    init_us = (perf_counter_ns()-start)/1000
    costs, fixed, tests = audit_costs(n, q, gain, path, scenarios, v)
    results = sweep(n, r, q, gain, costs, fixed, show)
    if name == "independent_lifts":
        check(q[-1] == n and costs == fixed, "rewiring should tie")
    if name == "two_components":
        check(len(tests["full_components"]) == 2, "component count")
        check(results["below_joint_optimum_count"]["incremental_greedy"] > 0,
              "greedy trap absent")
    if name == "path_switch":
        alternate = [(0, 3), (3, 1), (1, 2)]
        # Additional control preserving the degree of each labelled site.
        control = [(0, 1), (1, 3), (3, 2)]
        check(sorted(sum(i in e for e in path) for i in range(n)) ==
              sorted(sum(i in e for e in alternate) for i in range(n)), "degrees")
        check(all(sum(i in e for e in control) == sum(i in e for e in alternate)
                  for i in range(n)), "labelled degrees")
        alt_sides = cut_sides(n, alternate)[1]
        ctrl_sides = cut_sides(n, control)[1]
        alt = [tree_extra(q, mask, alt_sides) for mask in range(full+1)]
        ctrl = [tree_extra(q, mask, ctrl_sides) for mask in range(full+1)]
        check(fixed[9] == 6 and alt[9] == 4 and costs[9] == 4, "duplicate pair")
        check(ctrl[9] == 5 and exact(2, 4, ctrl, gain).bit_count() == 1,
              "labelled degree control")
        check(exact(2, 4, fixed, gain).bit_count() == 1, "path should allow one")
        check(exact(2, 4, alt, gain) == exact(2, 4, costs, gain) == 9, "parallel")
        best = exact(2, 6, alt, gain)
        check(best in (3, 10) and gain[best] > gain[9], "orthogonal")
        for tree in (path, control, alternate):
            for alpha in scenarios:
                for mask in (9, best):
                    check_bp(v, mask, tree, alpha, q)
        results["reversal"] = {
            "original_path": path, "rewired_path": alternate,
            "parallel_sites": [0, 3], "parallel_before_after": [fixed[9], alt[9]],
            "same_labelled_degrees_control_path": control,
            "parallel_control_cost": ctrl[9],
            "budget_4_control_best": gain[exact(2, 4, ctrl, gain)],
            "additional_posterior_checks": 3*len(scenarios)*2,
            "max_degree": 2, "budget_4_original_best": gain[exact(2, 4, fixed, gain)],
            "budget_4_rewired_best": gain[9], "budget_6_rewired_best": gain[best],
            "budget_6_rewired_sites": list(sites(best)),
        }
    return {"name": name, "n": n, "r": r, "directions": directions,
            "strengths": strengths, "lifted_rank": q[-1],
            "baseline_information_payload": 2*r*(n-1), "rank_gain_setup_us": init_us,
            "validation": tests, "comparisons": results}


def main():
    cases = [
        ("path_switch", [(1, 0), (0, 1), (1, 1), (1, 0)],
         [1.0]*4, {(2, 4), (2, 6)}),
        ("independent_lifts", [(1, 0, 0), (0, 1, 0), (0, 0, 1),
                              (1, 1, 0), (1, 0, 1), (0, 1, 1)],
         [1, 0.8, 0.9, 1.1, 0.7, 0.65], {(3, 10), (3, 15)}),
        ("two_components", [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0),
                            (1, -1, 0), (0, 0, 1), (1, 0, 0)],
         [1, 1.25, 0.9, 0.95, 1.05, 0.75, 1.1], {(2, 7), (4, 14), (5, 25)}),
        ("mixed_plane", [(1, 0), (0, 1), (1, 1), (1, -1), (1, 2), (1, 0)],
         [0.9, 1.1, 1, 0.75, 1.4, 1.25], {(2, 6), (4, 18), (5, 19)}),
    ]
    out = {
        "scope": "Synthetic design and exact real-valued two-pass GBP. Sites are zero-based.",
        "objective": "Mean conditional mutual information on z in nats. Two equiprobable design scenarios, not a continuous-law estimate.",
        "strength_scales": SCALES,
        "payload": "Additional real coordinates beyond 2r(n-1). Public static metadata and offline setup excluded. Private precisions range over an open set.",
        "comparisons": "K and extra budget are caps. Fixed path uses increasing site order. No-payload-cap is a reference only.",
        "timing": "Single grid search wall time per method divided by grid size, using shared precomputed utility and cost tables. Excludes validation, cost setup, and inference. Not deployment latency.",
        "bound": 1 - 1/math.e,
        "cases": [fixture(*case) for case in cases],
    }
    print(json.dumps(out, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
