"""Finite, exact audits for bridge.tex. Python 3.10+ standard library.

From relay/ run python3 -Bu theory/enumerate_bridge.py --out theory/finite
No dataset, pretrained model, network, random seed or numerical solver required.
"""
import argparse
import csv
import hashlib
import json
from collections import Counter
from fractions import Fraction as F
from itertools import combinations, permutations, product
from math import comb, factorial
from pathlib import Path


def write_table(out, name, rows):
    rows = list(rows)
    with (out / name).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"PASS {name} ({len(rows)} rows)", flush=True)
    return len(rows)


def pointwise(n):
    """All relative hash orders. The right-hand hash can also be reversed."""
    bins, reverse = Counter(), Counter()
    slots = tuple(range(2*n-1))
    for common in slots:
        for left in combinations(slots[:common] + slots[common+1:], n-1):
            a = sum(j < common for j in left)
            b = common - a
            bins[1 + max(a, b)] += 1
            reverse[1 + max(a, n-1-b)] += 1
    orders = sum(bins.values())
    assert orders == (2*n-1)*comb(2*n-2, n-1) == sum(reverse.values())
    for k in range(1, n+1):
        seen = sum(bins[j] for j in range(1, k+1))
        rev = sum(reverse[j] for j in range(1, k+1))
        ans = sum(F(comb(n-1, a)*comb(n-1, b)*factorial(a+b)*
                    factorial(2*n-2-a-b), factorial(2*n-1))
                  for a in range(k) for b in range(k))
        assert F(rev, orders) <= F(k*k, n*n) <= ans == F(seen, orders) <= F(k, n)
        if k == 1:
            assert ans == F(1, 2*n-1) and rev == 1
        yield dict(n=n, k=k, orders=orders, aligned=seen, reversed=rev,
                   sharp=ans, independent=F(k*k, n*n), anti=F(rev, orders))


def partition(n, d):
    return [tuple(range(r*n//d, (r+1)*n//d)) for r in range(d)]


def increasing_chain(p, block):
    paths = {}
    for y in block:
        best = max((paths[z] for z in paths if p[z] < p[y]), key=len, default=())
        paths[y] = best + (y,)
    return max(paths.values(), key=len)


def offsets(p, block):
    """Rows and keys are zero-based. For retained keys the slope is 2*p[y]."""
    seq = increasing_chain(p, block)
    a = [-10*len(p)**2]*len(p)
    a[p[seq[0]]] = 0
    for y, z in zip(seq, seq[1:]):
        a[p[z]] = a[p[y]] - (p[z]-p[y])*(y+z)
    return a, seq


def block_tensor(n, d):
    """Fixed B, indexed by witness, key, row. Outside-block entries are constant."""
    return [[[2*i*y if y in block else -10*n*n for i in range(n)]
             for y in range(n)] for block in partition(n, d)]


def bound(n, d, k):
    return min(F(1), F(comb(n, k)*d**k, factorial(k)))


def audit_histogram(n, d, hist):
    f = factorial(n)
    assert sum(hist.values()) == f
    for k in range(1, n+1):
        tail = sum(hist[j] for j in range(k, n+1))
        assert F(tail, f) <= bound(n, d, k)
    mean = F(sum(k*v for k, v in hist.items()), n*f)
    upper = sum(bound(n, d, k) for k in range(1, n+1)) / n
    assert mean <= upper
    return dict(n=n, d=d, permutations=f, accuracy=mean, upper=upper,
                perfect=hist[n], counts_0_to_n=" ".join(str(hist[k]) for k in range(n+1)))


def width(n):
    """Evaluate all n*d affine witnesses. No surrogate count is used for accuracy."""
    for d in range(1, n+1):
        blocks = partition(n, d)
        B = block_tensor(n, d)
        hist = Counter()
        for p in permutations(range(n)):
            A, kept = zip(*(offsets(p, block) for block in blocks))
            target = {y for chain in kept for y in chain}
            hits = set()
            for y in range(n):
                value, row = max((A[w][i] + B[w][y][i], -i)
                                 for w in range(d) for i in range(n))
                if -row == p[y]:
                    hits.add(y)
                    assert sum(A[w][i] + B[w][y][i] == value
                               for w in range(d) for i in range(n)) == 1
            assert hits == target
            hist[len(hits)] += 1
        row = audit_histogram(n, d, hist)
        assert row["accuracy"]**2 >= F(d*d*(n//d), n*n)
        if d == n:
            assert hist[n] == factorial(n)
        yield row


def feasible(M, assigned):
    """Independent strict difference-constraints test via max relaxation.

    Column c is assigned row assigned[c]. Rescale integral weights by k+1
    and require a unit margin. A nonnegative unscaled cycle becomes positive,
    and each negative simple cycle stays negative. A positive cycle improves
    some label in round k, otherwise every best path has <=k-1 edges.
    """
    k = len(assigned)
    edges = [(j, i, (k+1)*(M[j][c] - M[i][c]) + 1)
             for c, i in enumerate(assigned) for j in range(k) if i != j]
    scores = [0]*k
    for _ in range(k):
        nxt = scores[:]
        for j, i, gain in edges:
            nxt[i] = max(nxt[i], scores[j] + gain)
        if scores == nxt:
            return True
        scores = nxt
    return False


def oracle(n, d, B, name):
    """All minors, all lifts, all bijections, then all target permutations.

    The intercepts on a chosen subset must be simultaneously feasible.
    This optimizes the intercepts for each p with B held fixed.
    """
    matches, tested = {}, 0
    for k in range(1, n+1):
        for cols in combinations(range(n), k):
            valid = matches[cols] = set()
            for rows in combinations(range(n), k):
                found = set()
                for lift in product(range(d), repeat=k):
                    M = [[B[w][y][i] for y in cols] for i, w in zip(rows, lift)]
                    totals = {perm: sum(M[i][c] for c, i in enumerate(perm))
                              for perm in permutations(range(k))}
                    optimum = max(totals.values())
                    unique = sum(z == optimum for z in totals.values()) == 1
                    for perm, score in totals.items():
                        good = feasible(M, perm)
                        tested += 1
                        assert good == (score == optimum and unique)
                        if good:
                            found.add(tuple(rows[j] for j in perm))
                assert len(found) <= d**k
                valid.update(found)
    hist = Counter()
    by_size = sorted(matches, key=len, reverse=True)
    for p in permutations(range(n)):
        best = next(len(cols) for cols in by_size
                    if tuple(p[y] for y in cols) in matches[cols])
        if name == "slopes" and d == 1:
            assert best == len(increasing_chain(p, range(n)))
        if name == "constant":
            assert best == 1
        hist[best] += 1
    return dict(tensor=name, assignments=tested, **audit_histogram(n, d, hist))


def oracles(n):
    for d in range(1, min(2, n)+1):
        for name, B in (
            ("slopes", block_tensor(n, d)),
            ("constant", [[[0]*n for _ in range(n)] for _ in range(d)]),
            ("modular", [[[(17*i*y + 13*i*w + 7*y*w + 5*i*i*y*y) % 11
                           for i in range(n)] for y in range(n)] for w in range(d)]),
        ):
            yield oracle(n, d, B, name)


def joins():
    """Two documents each side, two keys, each incidence absent or +/-1.

    Score ties use the lexicographically first (key, left, right).
    """
    count, empty, ties = 0, 0, 0
    for x in product((None, -1, 1), repeat=8):
        left = {(z, i): x[2*z+i] for z, i in product(range(2), repeat=2)
                if x[2*z+i] is not None}
        right = {(z, j): x[4+2*z+j] for z, j in product(range(2), repeat=2)
                 if x[4+2*z+j] is not None}
        dense = [(a+b+z, -z, -i, -j) for (z, i), a in left.items()
                 for (w, j), b in right.items() if z == w]
        alternative = []
        for z in range(2):
            L = max(((a, -i) for (w, i), a in left.items() if w == z), default=None)
            R = max(((a, -i) for (w, i), a in right.items() if w == z), default=None)
            if L and R:
                alternative.append((L[0]+R[0]+z, -z, L[1], R[1]))
        ans = max(dense, default=None)
        assert ans == max(alternative, default=None)
        count += 1
        if ans is None:
            empty += 1
        elif sum(a[0] == ans[0] for a in dense) > 1:
            ties += 1
    assert count == 3**8
    return dict(instances=count, empty=empty, tied_nonempty=ties, disagreements=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("theory/finite"))
    parser.add_argument("--n", type=int, default=8, choices=range(1, 10))
    parser.add_argument("--oracle-n", type=int, default=5, choices=range(1, 7))
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Assertions are required. Remove -O or PYTHONOPTIMIZE.")
    args.out.mkdir(parents=True, exist_ok=True)
    info = dict(n=args.n, oracle_n=args.oracle_n, joins=joins(),
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    for name, method, end in [("pointwise", pointwise, args.n),
                              ("oracle", oracles, args.oracle_n), ("width", width, args.n)]:
        info[name+"_rows"] = write_table(args.out, name+".csv",
                                         (r for n in range(1, end+1) for r in method(n)))
    text = json.dumps(info, sort_keys=True, indent=2)
    (args.out / "summary.json").write_text(text+"\n", encoding="utf-8")
    print("PASS", text)


if __name__ == "__main__":
    main()
