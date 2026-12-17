"""Exact validation of the coverage rule, using only the standard library.

From relay/ run python3 -Bu theory/enumerate_rule.py --out theory/finite
All inputs are synthetic and integral. No model, GPU, dataset or downloads.
"""
import argparse
import hashlib
import json
from itertools import combinations, product
from pathlib import Path


def ranked_pair(score, i, j):
    # max() prefers lexicographically first unordered pair in a score tie.
    return score, -min(i, j), -max(i, j)


def top2(a, b, decrement):
    # The two partial lists derive from disjoint sets of original masks.
    return sorted(a + [(s-decrement, negj) for s, negj in b], reverse=True)[:2]


def transform(right, mask, sigma, weights):
    buckets = [[] for _ in range(1 << len(weights))]
    for j in right:
        t = mask[j]
        buckets[t] = top2(buckets[t], [(sigma[j], -j)], 0)
    for bit, w in enumerate(weights):
        step = 1 << bit
        for lo in range(0, len(buckets), 2*step):
            for k in range(lo, lo+step):
                a, b = buckets[k], buckets[k+step]
                buckets[k], buckets[k+step] = top2(a, b, 0), top2(a, b, w)
    return buckets


def indexed(rows, weights, keys):
    """Evaluate all keys, including the free wildcard, in three ways.

    The full transform, restricted transform and cheaper-of-direct-or-restricted
    versions are checked separately. The direct reference uses a different
    union expression and directly examines both directions of a pair.
    """
    r = len(weights)
    masks = [a for _, a, _, _ in rows]
    sigma = [c + sum(w for t, w in enumerate(weights) if a >> t & 1)
             for c, a, _, _ in rows]
    answers = [[], [], []]
    for z in range(-1, keys):
        left = [i for i, row in enumerate(rows) if z < 0 or row[2] >> z & 1]
        right = [j for j, row in enumerate(rows) if z < 0 or row[3] >> z & 1]
        if not left or not right:
            continue
        bonus = 0 if z < 0 else 2
        active = [k for k in range(r) if any(masks[i] >> k & 1 for i in left)
                  and any(masks[j] >> k & 1 for j in right)]
        reduced = [sum(((a >> k) & 1) << t for t, k in enumerate(active)) for a in masks]
        subweights = [weights[t] for t in active]
        for variant, (mask, wt) in enumerate(((masks, weights), (reduced, subweights))):
            table = transform(right, mask, sigma, wt)
            # Test every transformed bucket prior to self-exclusion.
            for s, bucket in enumerate(table):
                direct = [(sigma[j] - sum(w for t, w in enumerate(wt)
                                          if (s & mask[j]) >> t & 1), -j)
                          for j in right]
                assert bucket == sorted(direct, reverse=True)[:2]
            for i in left:
                for best, negj in table[mask[i]]:
                    if i != -negj:
                        answers[variant].append(ranked_pair(sigma[i] + best + bonus, i, -negj))
                        break
        size = len(active)
        if len(left)*len(right) <= len(left)+len(right)+size*2**size:
            for i in left:
                for j in right:
                    if i != j:
                        loss = sum(w for k, w in enumerate(weights)
                                   if (masks[i] & masks[j]) >> k & 1)
                        answers[2].append(ranked_pair(sigma[i]+sigma[j]-loss+bonus, i, j))
        else:
            for i in left:
                for score, negj in table[reduced[i]]:
                    if i != -negj:
                        answers[2].append(ranked_pair(sigma[i]+score+bonus, i, -negj))
                        break
    return [max(group, default=None) for group in answers]


def reference(rows, weights):
    choices = []
    for i, j in combinations(range(len(rows)), 2):
        l, x, emit_i, name_i = rows[i]
        r, y, emit_j, name_j = rows[j]
        link = bool((emit_i & name_j) or (emit_j & name_i))
        gain = sum(w for t, w in enumerate(weights) if (x | y) >> t & 1)
        choices.append(ranked_pair(l+r+gain+2*link, i, j))
    winner = max(choices, default=None)
    tied = bool(choices) and sum(c[0] == winner[0] for c in choices) > 1
    return winner, tied


def audit(n, weights, keys):
    row_types = tuple(product((-1, 1), range(2**len(weights)), range(2**keys), range(2**keys)))
    cases = ties = empty = 0
    for rows in product(row_types, repeat=n):
        ans, tied = reference(rows, weights)
        got = indexed(rows, weights, keys)
        assert got == [ans]*3, (rows, weights, ans, got)
        cases += 1
        ties += int(tied)
        empty += int(ans is None)
    assert cases == len(row_types)**n
    result = dict(n=n, weights=weights, named_keys=keys, cases=cases,
                  tied=ties, empty=empty, disagreements=0)
    print("PASS", result, flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("theory/finite"))
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Remove -O or PYTHONOPTIMIZE. Assertions must be active.")
    suites = [(1, (1, 2), 1), (2, (1, 2), 2), (3, (), 1),
              (3, (0, 2), 1), (3, (1, 2), 1), (4, (1, 2), 0)]
    tests = [audit(*s) for s in suites]
    summary = dict(script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   suites=tests, cases=sum(a["cases"] for a in tests),
                   tied=sum(a["tied"] for a in tests),
                   empty=sum(a["empty"] for a in tests), disagreements=0)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out/"rule.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf-8")
    print("PASS", summary["cases"], "exact rule instances")


if __name__ == "__main__":
    main()
