"""Exact independent checks of weighted relay stars, dual chains and trees."""
from collections import Counter, defaultdict
from fractions import Fraction as F
from functools import cache
from itertools import combinations, product
from random import Random

from check_followups import check


@cache
def partitions(k):
    """Insert the last terminal as a singleton or in exactly one old block."""
    if k == 1:
        return ((1,),)
    bit = 1 << (k - 1)
    result = []
    for p in partitions(k - 1):
        result.append(p + (bit,))
        for j, block in enumerate(p):
            result.append(p[:j] + p[j + 1:] + (block | bit,))
    return tuple(sorted(result, key=len, reverse=True))


def rank(p, mask):
    return sum(bool(b & mask) for b in p) - 1


def tree_cost(k, costs):
    # A star merges all components it meets. If a relay is used twice,
    # their union connects at least as much and costs no more.
    best = {tuple(1 << i for i in range(k)): 0}
    for p in partitions(k):
        if p not in best:
            continue
        for mask, cost in costs.items():
            if rank(p, mask) <= 0:
                continue
            merged = sum(b for b in p if b & mask)
            q = tuple(sorted([b for b in p if not b & mask] + [merged]))
            candidate = best[p] + cost
            if q not in best or candidate < best[q]:
                best[q] = candidate
    return best[((1 << k) - 1,)]


def dual(records, k, prices, order=None):
    valid = set(partitions(k))
    weights = {}
    for blocks, weight in records:
        p = tuple(sorted(blocks))
        assert p in valid and p not in weights and F(weight) >= 0
        if not F(weight):
            continue
        weights[p] = F(weight)
        if order is not None:
            for b in p:
                idx = [r for r, i in enumerate(order) if b & (1 << i)]
                assert idx[-1] - idx[0] + 1 == len(idx)
    if order is not None:
        chain = sorted(weights, key=len)
        for coarse, fine in zip(chain, chain[1:]):
            assert all(any(b & c == b for c in coarse) for b in fine)
    for (_, mask), price in prices.items():
        assert sum(w * rank(p, mask) for p, w in weights.items()) <= price
    return sum(w * (len(p) - 1) for p, w in weights.items())


def verify(row):
    k, columns, order = row['k'], row['columns'], row['order']
    assert k == 4 and sorted(order) == list(range(k))
    assert columns and all(len(col) == k and any(col) for col in columns)
    assert all(type(v) is int and v >= 0 for col in columns for v in col)
    s = min(v for col in columns for v in col if v)
    prices, anchored, costs = {}, {}, {}
    for j, col in enumerate(columns):
        first = next(i for i in order if col[i])
        neighbors = sum(1 << i for i, b in enumerate(col) if b)
        mask = neighbors
        while mask:
            if mask.bit_count() >= 2:
                cost = sum(b for i, b in enumerate(col) if mask & (1 << i))
                costs[mask] = min(costs.get(mask, cost), cost)
                prices[j, mask] = F(cost, s) - mask.bit_count() + 1
                discount = F(col[first] - s, s) if mask & (1 << first) else 0
                anchored[j, mask] = prices[j, mask] - discount
            mask = (mask - 1) & neighbors

    x = {}
    for j, mask, value in row['x']:
        assert (j, mask) in prices and (j, mask) not in x and F(value) >= 0
        x[j, mask] = F(value)
    for p in partitions(k):
        assert sum(v * rank(p, mask) for (_, mask), v in x.items()) >= len(p) - 1
    optimal = dual(row['y'], k, prices)
    assert sum(v * prices[key] for key, v in x.items()) == optimal
    lower = dual(row['z'], k, anchored, order)
    beta, bound, tree = (F(row[key]) for key in ('beta', 'bound', 'tree'))
    assert beta == s * (k - 1 + optimal)
    assert bound == s * (k - 1 + lower)
    assert bound <= beta <= tree == tree_cost(k, costs)
    return beta, bound, tree


def cases():
    rng = Random(492186)
    triples = list(combinations(range(4), 3))
    rooted = triples[:3]

    def lengths(groups, draw):
        return tuple(tuple(draw(i) if i in g else 0 for i in range(4)) for g in groups)

    for values in product((1, 2), repeat=9):
        it = iter(values)
        yield 'binary', lengths(rooted, lambda i: next(it))
    for _ in range(128):
        yield 'rooted', lengths(rooted, lambda i: 2 if i == 0 else rng.randint(2, 12))
    for remote in product((2, 3, 8), repeat=3):
        yield 'structured', lengths(rooted, lambda i: 2 if i == 0 else remote[i - 1])
    for _ in range(128):
        yield 'triples', lengths(triples, lambda i: rng.randint(1, 6))


def run():
    rows = check('stretch')['stretch']
    assert isinstance(rows, list) and rows
    observed = Counter((r['family'], tuple(map(tuple, r['columns']))) for r in rows)
    assert observed == Counter(cases())
    counts = defaultdict(Counter)
    for row in rows:
        beta, bound, tree = verify(row)
        family = row['family']
        if family == 'structured':
            remote = [max(c[i] for c in row['columns']) for i in (1, 2, 3)]
            assert beta == sum(remote) + 3 and tree == beta + 1
        c = counts[family]
        c['rows'] += 1
        c['tight'] += bound == beta
        c['strict_vs_tree'] += beta < tree
        c['tight_and_strict'] += bound == beta < tree
    for name, c in sorted(counts.items()):
        print(name, dict(c), 'coverage', f"{c['tight']}/{c['rows']}")


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Enable assertions')
    run()
