"""Audit the continuous-reliability replay using only the standard library.

Rebuild directed packet counts and feasible widths, fit slopes from the KL
series, and check the full-rank control. Prediction losses are archived
measurements. No Gaussian solves or sensor draws are repeated here.
"""
from collections import Counter
from functools import lru_cache
from itertools import product
from math import isclose, isfinite, log2
from statistics import mean

from check_followups import check

BLOCK = 120
HEADER = 16
LIMITS = tuple(range(54, 136, 9))


def near(x, y):
    assert isclose(x, y, rel_tol=1.e-10, abs_tol=1.e-12), (x, y)


def losses(pair):
    assert len(pair) == 2 and all(isfinite(v) and v >= 0 for v in pair)


@lru_cache(None)
def packets(sites, rotate):
    centers = range(sites) if rotate else (0,)
    links = Counter()
    for center in centers:
        for i in range(sites):
            if i != center:
                links[i, center] += 1
                links[center, i] += 1
    assert BLOCK % len(centers) == 0
    return BLOCK // len(centers), max(links.values()), sum(links.values())


def budget(cap, fields, first, traffic):
    frames, busiest, count = traffic
    # Descend to the first feasible integer width. Work in bytes per block
    # until both the header and partial final byte have been accounted for.
    for width in range(42, first - 1, -1):
        size = HEADER + (frames * fields * width + 7) // 8
        if size * busiest * 8 <= cap * BLOCK:
            return width, size * busiest * 8 / BLOCK, size * count * 8 / BLOCK
    raise AssertionError('no feasible width')


def audit_rate(row, rotate, rank):
    cap = row['F']
    plans = [budget(cap, 9, 3, packets(n, rotate)) for n in (3, 4)]
    dim = rank + rank * (rank + 1) // 2
    plans.append(budget(cap, dim, 1, (BLOCK, 1, 2)))
    widths, peaks, costs = zip(*plans)
    assert tuple(row['widths']) == widths
    assert all(type(w) is int for w in row['widths'])
    for value, expected in zip(row['peaks'], peaks, strict=True):
        near(value, expected)
    near(row['total'], sum(costs))
    assert isfinite(row['kl']) and row['kl'] > 0
    losses([row['energy'], row['mse']])
    for key in ('clip', 'repair'):
        assert type(row[key]) is int and row[key] >= 0


def slope(rows):
    x = [row['F'] for row in rows[-6:]]
    y = [-log2(row['kl']) for row in rows[-6:]]
    x0, y0 = mean(x), mean(y)
    return sum((a-x0)*(b-y0) for a, b in zip(x, y)) / sum((a-x0)**2 for a in x)


def audit_case(case):
    rank = case['rank']
    assert 0 <= case['err'] < 1.e-9
    losses(case['exact'])
    print('rank', rank, 'Schur max %.3g  exact energy %.7g  mse %.7g' %
          (case['err'], *case['exact']))
    found = {}
    for rec in case['records']:
        rot, proj = rec['rotate'], rec['project']
        assert type(rot) is bool and type(proj) is bool
        assert (rot, proj) not in found
        rows = rec['rows']
        assert tuple(row['F'] for row in rows) == LIMITS
        for row in rows:
            audit_rate(row, rot, rank if proj else 3)
        fitted = slope(rows)
        near(rec['slope'], fitted)
        theory = 1/3 if rot and proj and rank < 3 else 2/9
        r = rows[LIMITS.index(90)]
        counts = [sum(row[k] for row in rows) for k in ('clip', 'repair')]
        print('  %-8s %-7s slope %.6f vs %.6f  @90 KL %.7g  energy %.7g  '
              'mse %.7g  total %.3f  grid clip/repair %d/%d' %
              ('rotating' if rot else 'fixed', 'project' if proj else 'full',
               fitted, theory, r['kl'], r['energy'], r['mse'], r['total'], *counts))
        found[rot, proj] = rows
    assert set(found) == set(product((False, True), repeat=2))
    if rank == 3:
        for rot in (False, True):
            assert found[rot, False] == found[rot, True]


def run():
    doc = check('continuous')['continuous']
    assert [entry['fold'] for entry in doc] == [0, 1]
    for entry in doc:
        f = entry['fold']
        assert entry['n'] == (4449, 8897)[f]
        values = entry['sv']
        assert len(values) == 7
        for sv in values:
            assert len(sv) == 3 and all(isfinite(v) and v >= 0 for v in sv)
        losses(entry['ridge'])
        print('fold %d  n %d  min singular value %.7g  ridge energy %.7g  mse %.7g' %
              (f, entry['n'], min(map(min, values)), *entry['ridge']))
        assert sorted(c['rank'] for c in entry['cases']) == [1, 2, 3]
        for case in entry['cases']:
            audit_case(case)


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Enable assertions')
    run()
