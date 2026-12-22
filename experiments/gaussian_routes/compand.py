"""Unbounded companding and its matched uniform control on continuous inputs.

The rotating hub decodes the incoming messages and sends one requantized
sum. The return star simply forwards a single quantized gateway posterior.
"""
import json
from pathlib import Path

import numpy as np

import continuous as c


def compand(a, calibration, b, counts):
    """One sign bit and b-1 magnitude bits, rounded toward zero."""
    assert 1 <= b <= 42
    s = calibration / 8.0  # c.scales returns twice the validation maximum
    assert np.isfinite(s).all() and np.all(s > 0) and np.isfinite(a).all()
    x = np.abs(a)
    levels = 1 << (b - 1)
    j = np.minimum(np.floor(levels * (x / (s + x))), levels - 1).astype(np.int64)
    assert np.all((j >= 0) & (j < levels))
    # Encode the sign explicitly, including the two possible zero symbols.
    code = j + levels * np.signbit(a).astype(np.int64)
    assert np.all((code >= 0) & (code < (1 << b)))
    mag = code % levels
    decoded = (s * mag) / (levels - mag)
    out = np.where(code >= levels, -decoded, decoded)
    # For y=x/(s+x), z=j/levels, x-Q(x)=s(y-z)/[(1-y)(1-z)].
    # Use z <= y and y-z <= 1/levels to obtain the pointwise bound.
    tolerance = 32.0 * np.finfo(float).eps * (s+x)**2 / s
    assert np.isfinite(out).all()
    assert np.all(decoded <= x + tolerance)
    assert np.all(np.abs(a-out) <= (s+x)**2 / (s*levels) + tolerance)
    return out


def reduce(x, n, rotate, b, s, counts):
    """Count only actual transmissions. The gateway's observation stays local."""
    assert x.shape[1:] == (n, 9) and c.FRAMES % n == 0
    assert np.isfinite(x).all()
    hubs = ((np.arange(len(x)) % c.FRAMES) // (c.FRAMES // n)
            if rotate else np.zeros(len(x), dtype=int))
    result = np.empty_like(x[:, 0])
    for hub in range(n if rotate else 1):
        rows = x[hubs == hub]
        if not len(rows):
            continue
        # The gateway does not send its own data to a different hub.
        leaves = [j for j in range(1, n) if j != hub]
        partial = c.quant(rows[:, leaves], s, b, counts).sum(axis=1)
        if hub:
            partial = c.quant(rows[:, hub] + partial, (n-1)*s, b, counts)
        result[hubs == hub] = rows[:, 0] + partial
    assert np.isfinite(result).all()
    return result


def validate(report, mode):
    assert report['n'] > 0 and len(report['cases']) == 3
    for case in report['cases']:
        assert case['err'] < 1.e-9
        outputs = {}
        for rec in case['records']:
            assert np.isfinite(rec['slope'])
            for row in rec['rows']:
                assert row['kl'] > 0 and min(row['energy'], row['mse']) >= 0
                assert max(row['peaks']) <= row['F']
                if mode == 'compand':
                    assert row['clip'] == 0
            key = (rec['rotate'], rec['project'])
            outputs[key] = json.dumps([rec['rows'], rec['slope']], allow_nan=False)
        assert len(outputs) == 4
        if case['rank'] == 3:
            for rotate in (False, True):
                assert outputs[rotate, False] == outputs[rotate, True]


def main():
    if not __debug__:
        raise SystemExit('Enable assertions')
    base_reduce, base_quant = c.reduce, c.quant
    results = {}
    try:
        c.reduce = reduce
        for mode, quant in (('compand', compand), ('uniform', base_quant)):
            c.quant = quant
            results[mode] = []
            for fold in (0, 1):
                print(mode, fold, flush=True)
                report = c.run(fold)
                validate(report, mode)
                results[mode].append(report)
    finally:
        c.reduce, c.quant = base_reduce, base_quant
    Path('compand.json').write_text(json.dumps(results, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
