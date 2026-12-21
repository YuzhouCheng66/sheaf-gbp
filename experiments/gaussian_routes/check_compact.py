"""Post hoc compact partial-sum pricing on the archived bandwidth risk grid.

Run python3 -B check_compact.py or add --full for all policy details in JSON.
One publicly fixed width pair per block, one packet per tree and direction.
Reprice the existing schedules without changing their integer sums. No packet
timing, new numerical inference, or fitting on individual test items.
"""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations, product
import json
from math import isfinite

from check_followups import check

WIDTHS = list(product(range(17), repeat=2))
CAPS = (24, 32, 40, 48, 56, 64, 80, 96)
GRAPHS = ("path", "ring", "radius2", "complete")
METHODS = (*GRAPHS, "radius2_equal", "fixed", "star")
HEADER = 16


def sides(n, tree):
    """Directed arcs paired with their sender-component sizes."""
    adj = [[] for _ in range(n)]
    assert len(tree) == n-1
    for u, v in tree:
        assert 0 <= u < v < n
        adj[u].append(v)
        adj[v].append(u)
    order, parent = [0], {0: None}
    for u in order:
        for v in adj[u]:
            if v not in parent:
                parent[v] = u
                order.append(v)
    if len(order) < n:
        return {}
    sizes = [1] * n
    arcs = {}
    for v in order[:0:-1]:
        k, u = sizes[v], parent[v]
        sizes[u] += k
        arcs[v, u], arcs[u, v] = k, n-k
    assert sizes[0] == n and max(arcs.values()) == n-1
    return arcs


def network(n, method):
    return {(u, v) for u, v in combinations(range(n), 2)
            if (v-u == 1 if method == "path" else
                min(v-u, n+u-v) <= {"ring": 1, "radius2": 2, "complete": n}[method])}


def arc_profiles(n, method, trees):
    """Return arc-load multiplicities and one arc dominant for every width pair."""
    hist = defaultdict(list)
    assert len(trees) == dict(path=1, ring=n, radius2=2*n, complete=n)[method]
    for tree in trees:
        arcs = sides(n, tree)
        assert len(arcs) == 2*(n-1)
        for edge, k in arcs.items():
            hist[edge].append(k)
    assert {tuple(sorted(e)) for e in hist} == network(n, method)
    counts = Counter(tuple(sorted(x)) for x in hist.values())
    heaviest = max(counts)
    # Consequently the average peak of any width mixture is exactly the
    # peak of its average directed loads, even if a budget is not saturated.
    assert all(len(v) == len(heaviest) and all(i <= j for i, j in zip(v, heaviest))
               for v in counts)
    return counts, heaviest


@lru_cache(None)
def prices(frames, k):
    """Exact packet length in bytes, with no message when both fields vanish."""
    out = []
    for b, p in WIDTHS:
        size = (1 + k*((1 << b)-1))**3 * (1 + k*((1 << p)-1))**6
        length = (size**frames - 1).bit_length()
        out.append(HEADER + (length+7)//8 if length else 0)
    return out


def fixed_tree(n):
    """Enumerate all available trees. Verify a simultaneous minimizer over widths."""
    profiles = Counter()
    example = {}
    for tree in combinations(sorted(network(n, "radius2")), n-1):
        arcs = sides(n, tree)
        if not arcs:
            continue
        signature = tuple(sorted(min(arcs[u, v], arcs[v, u]) for u, v in tree))
        profiles[signature] += 1
        example.setdefault(signature, tree)
    assert sum(profiles.values()) == {6: 384, 7: 1183}[n]
    # Before rounding the product of opposite alphabet sizes is smallest
    # at k=1 since (1+kq)(1+(n-k)q) = 1+nq+k(n-k)q^2. Verify the same
    # comparison after rounding for every pair on the saved grid.
    pairs = {k: [a+b for a, b in zip(prices(120*n, k), prices(120*n, n-k))]
             for k in range(1, n//2+1)}
    assert all(a <= b for costs in pairs.values() for a, b in zip(pairs[1], costs))
    optimum = min(profiles)
    cost = lambda sig: [sum(pairs[k][i] for k in sig) for i in range(len(WIDTHS))]
    fixed = cost(optimum)
    assert all(a <= b for sig in profiles for a, b in zip(fixed, cost(sig)))
    star = [(n-1)*x for x in pairs[1]]
    return fixed, star, dict(trees=sum(profiles.values()), signature=optimum,
                             multiplicity=profiles[optimum], example=example[optimum])


def all_costs(n, plans):
    """Integer block prices. Peak is bits per directed link, total is bytes."""
    assert set(plans) == set(GRAPHS)
    B = 120*n
    costs = {}
    for method, trees in plans.items():
        assert B % len(trees) == 0
        counts, worst = arc_profiles(n, method, trees)
        per_arc = {v: list(map(sum, zip(*(prices(B//len(trees), k) for k in v))))
                   for v in counts}
        peak = [8*x for x in per_arc[worst]]
        total = [sum(m*per_arc[v][i] for v, m in counts.items()) for i in range(len(WIDTHS))]
        costs[method] = peak, total
    assert costs["path"][0] == [8*x for x in prices(B, n-1)]
    fixed, star, evidence = fixed_tree(n)
    costs["fixed"] = costs["path"][0], fixed
    costs["star"] = costs["path"][0], star
    costs["radius2_equal"] = costs["radius2"]
    for method in GRAPHS:
        assert all(x <= y for x, y in zip(star, costs[method][1]))
    return costs, evidence


def allocate(prices_, loss, cap, eligible, single):
    """Validation lower envelope at one scalar cap. Or choose one feasible pair."""
    if single:
        return [(min((i for i in eligible if prices_[i] <= cap),
                     key=lambda i: (loss[i], prices_[i], i)), 1.)]
    hull = []
    for x, y, i in sorted((prices_[i], loss[i], i) for i in eligible):
        if hull and (hull[-1][0] == x or hull[-1][1] <= y):
            continue
        while len(hull) >= 2:
            a, u, _ = hull[-2]
            b, v, _ = hull[-1]
            if (y-v)*(b-a) > (v-u)*(x-b):
                break
            hull.pop()
        hull.append((x, y, i))
    if cap >= hull[-1][0]:
        assert hull[-1][1] == min(loss[i] for i in eligible)
        return [(hull[-1][2], 1.)]
    for (x, y, i), (z, v, j) in zip(hull, hull[1:]):
        if x <= cap <= z:
            slope = (v-y)/(z-x)
            assert slope < 0 and all(loss[k] >= y + (prices_[k]-x)*slope - 1.e-12
                                     for k in eligible)
            w = (cap-x)/(z-x)
            return [(k, q) for k, q in ((i, 1-w), (j, w)) if q]
    raise AssertionError("infeasible budget")


def evaluate(row, costs, axis, cap, single=False):
    B = 120*row["sites"]
    result = {}
    test = row["test"]["grid"]
    for label in (*METHODS, "fixed_oracle"):
        method = "fixed" if label == "fixed_oracle" else label
        fit = row["test"] if label == "fixed_oracle" else row["validation"]
        loss = [x[0] for x in fit["grid"]]
        eligible = [i for i, (b, p) in enumerate(WIDTHS) if method != "radius2_equal" or b == p]
        mix = allocate(costs[method][axis], loss, cap*B, eligible, single)

        def avg(data):
            return sum(w*data[i] for i, w in mix)

        peak, total = [avg(prices_)/B for prices_ in costs[method]]
        assert (peak, total)[axis] <= cap + 1.e-10
        result[label] = dict(mix=[(*WIDTHS[i], w) for i, w in mix], peak=peak, total=total,
                             test=[avg(metric) for metric in zip(*test)])
    assert result["fixed_oracle"]["test"][0] <= result["fixed"]["test"][0] + 1.e-12
    if axis == 0:
        assert result["path"]["test"] == result["fixed"]["test"] == result["star"]["test"]
    return result


def run():
    db = check("bw")["bandwidth"]
    assert [(r["name"], r["fold"]) for r in db] == list(product(("sarcos", "mfeat"), (0, 1)))
    cached, records = {}, []
    for row in db:
        n, plans = row["sites"], row["trees"]
        assert n == (7 if row["name"] == "sarcos" else 6)
        for data in (row["validation"], row["test"]):
            assert len(data["grid"]) == len(WIDTHS)
            assert all(len(v) == 5 and all(isfinite(x) and x >= 0 for x in v)
                       and v[3] <= v[4] <= data["rows"] for v in data["grid"])
        if n not in cached:
            cached[n] = plans, all_costs(n, plans)
        assert plans == cached[n][0]
        costs, proof = cached[n][1]
        record = dict(name=row["name"], fold=row["fold"], fixed_tree=proof)
        for axis, caps in enumerate((CAPS, (12*(n-1), 24*n))):
            for single in (False, True):
                key = ("peak", "total")[axis] + ("_single" if single else "_mix")
                record[key] = {cap: evaluate(row, costs, axis, cap, single) for cap in caps}
        for old in row["runs"]["path"]:
            new = record["peak_mix"][old["F"]]["path"]
            assert abs(new["test"][0]-old["test"][0]) < 1.e-12
        records.append(record)
    return records


def report(records):
    for label in ("peak_mix", "peak_single", "total_mix", "total_single"):
        cells = [v for r in records for v in r[label].values()]
        print(label, len(cells), "cells. Lower radius2 KL / MSE / local distortion")
        for ref in ("fixed", "fixed_oracle", "ring", "radius2_equal"):
            print("vs", ref, *(sum(v["radius2"]["test"][i] < v[ref]["test"][i]
                                  for v in cells) for i in range(3)))
    for r in records:
        print(r["name"], r["fold"], "available fixed tree", r["fixed_tree"])
        for label in ("peak_mix", "peak_single", "total_mix", "total_single"):
            grid = r[label]
            print(label, "radius2 lower KL than fixed test oracle",
                  sum(x["radius2"]["test"][0] < x["fixed_oracle"]["test"][0]
                      for x in grid.values()), "/", len(grid))
            for cap, values in grid.items():
                if label == "peak_mix" and cap == 48:
                    print("method peak_bits total_bytes KL MSE local_distortion widths")
                    for name, v in values.items():
                        print(name, *(f"{x:.9g}" for x in (v["peak"], v["total"], *v["test"][:3])),
                              v["mix"])
                if label == "total_mix":
                    print(cap, "KL", {k: round(v["test"][0], 10) for k, v in values.items()})


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    if parser.parse_args().full:
        print(json.dumps(run(), allow_nan=False))
    else:
        report(run())
