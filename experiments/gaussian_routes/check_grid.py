"""Check matched scalar codes and six-point fits without rerunning SARCOS.

The reported posteriors and held-out losses are archived measurements.
Pass --all to print every rank and route, including full-rank controls.
"""
import argparse
from contextlib import redirect_stdout
from fractions import Fraction
from io import StringIO
from itertools import combinations
from math import log2

from check_continuous import audit_case, near
from check_followups import check


def fit(x, y):
    """Least-squares slope with intercept, exact for integer inputs."""
    pairs = list(combinations(zip(x, y, strict=True), 2))
    numerator = sum((a-b)*(u-v) for (a, u), (b, v) in pairs)
    denominator = sum((a-b)**2 for (a, _), (b, _) in pairs)
    return Fraction(numerator, denominator) if isinstance(numerator, int) else numerator/denominator


def decompose(record, rank):
    rows = record['rows'][-6:]
    cap = [r['F'] for r in rows]
    width = [min(r['widths']) for r in rows]
    loss = [-log2(r['kl']) for r in rows]
    joint = record['rotate'] and record['project'] and rank < 3
    limit = Fraction(1, 3) if joint else Fraction(2, 9)
    assert cap == [90, 99, 108, 117, 126, 135]
    assert width == ([14, 16, 17, 19, 20, 22] if joint else [9, 10, 11, 12, 13, 14])
    grid = 2 * fit(cap, width)
    assert grid == (Fraction(12, 35) if joint else limit)
    residual = fit(cap, [z-2*b for z, b in zip(loss, width)])
    measured = fit(cap, loss)
    near(measured, grid+residual)
    near(measured, record['slope'])
    return limit, grid-limit, residual, measured, fit(width, loss)


def run(show_all=False):
    codes = check('compand')['compand']
    panels = {'uniform2': codes['uniform'], 'uniform8': check('grid')['grid'],
              'compand': codes['compand']}
    print('Minimum widths at caps 90,99,108,117,126,135')
    print('Rotating restricted rank 1/2: 14,16,17,19,20,22. Twice the width slope = 12/35.')
    print('Others: 9,10,11,12,13,14. Twice the width slope = 2/9.')
    print('fold rank rotating restricted code  KL@90 energy@90 MSE@90 clips@90 '
          'limit grid-minus-limit residual fitted per-width')
    totals = {name: [0, 0] for name in panels}
    for fold, count in enumerate((4449, 8897)):
        baseline = panels['compand'][fold]
        for docs in panels.values():
            assert len(docs) == 2
            panel = docs[fold]
            assert panel['fold'] == fold and panel['n'] == count
            assert all(panel[k] == baseline[k] for k in ('sv', 'rho', 'ridge'))
            assert [case['rank'] for case in panel['cases']] == [1, 2, 3]
            for case, reference in zip(panel['cases'], baseline['cases'], strict=True):
                assert case['exact'] == reference['exact'] and case['err'] == reference['err']
                with redirect_stdout(StringIO()):
                    audit_case(case)  # Includes independent byte and full-rank checks.
        for idx, rank in enumerate((1, 2, 3)):
            for pos, rec in enumerate(baseline['cases'][idx]['records']):
                rotate, project = rec['rotate'], rec['project']
                display = show_all or (rank == 2 and rotate and project)
                for name, docs in panels.items():
                    record = docs[fold]['cases'][idx]['records'][pos]
                    assert (record['rotate'], record['project']) == (rotate, project)
                    for x, y in zip(record['rows'], rec['rows'], strict=True):
                        assert all(x[k] == y[k] for k in ('F', 'widths', 'peaks', 'total'))
                        totals[name][0] += x['clip']
                        totals[name][1] += x['repair']
                    limit, delta, residual, measured, per_bit = decompose(record, rank)
                    if display:
                        point = record['rows'][-6]
                        print(f"{fold} {rank} {int(rotate)} {int(project)} {name:8} "
                              f"{point['kl']:.9g} {point['energy']:.9f} {point['mse']:.9f} "
                              f"{point['clip']} {limit} {delta} {residual:+.9f} "
                              f"{measured:.9f} {per_bit:.8f}")
                        if name == 'uniform8':
                            ratio = point['kl']/rec['rows'][-6]['kl']
                            print(f"  uniform8 / compand KL at 90 bits = {ratio:.6f}")
    print('Grid totals [clips, repairs] across all coded runs', totals)


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Enable assertions')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--all', action='store_true', help='show all 72 slope fits')
    run(parser.parse_args().all)
