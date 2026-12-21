"""Read the frozen PRISM panels from the experiment root. No fitting or writes.

Only tr and yt are training inputs. The caller must hide all unqueried cells
of te and reserve yv for scoring. See shift/LOOM2-PROBE.md.
"""
import csv
from functools import lru_cache
import hashlib
import io
from itertools import combinations
from pathlib import Path

import numpy as np


_PANEL = Path('results/shift/prism-panel.csv')
_EXPECTED = 'f0374421d9f733cfe2b30e99ba93e4e7e0de7c1d129a2632c71cf6bcdde1f26c'
_POOL = Path('private/prism')
_TAGS = {'prompt': 'llm', 'tau': 'tau'}
_ROLES = tuple(combinations(range(8), 4))


def _checked(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f'Not the locked PRISM snapshot: {path}')
    return data


@lru_cache(maxsize=2)
def _records(kind):
    if kind not in _TAGS:
        raise ValueError("kind must be 'prompt' or 'tau'")
    data = _checked(_PANEL, _EXPECTED)
    table = csv.DictReader(io.StringIO(data.decode('utf-8')))
    return tuple(sorted((r for r in table if r['tag'] == _TAGS[kind]),
                        key=lambda r: int(r['rep'])))


def _load(row, part):
    path = _POOL / (row['tag'] + row['rep'] + '-' + part + '.npz')
    with np.load(io.BytesIO(_checked(path, row[part])), allow_pickle=False) as archive:
        x, c, t, ids = (archive[k] for k in ('X', 'C', 'T', 'idx'))
    n = int(row['n' if part == 'fit' else 'test'])
    g, d = (15, 8) if row['tag'] == 'llm' else (8, 4)
    if x.shape != (n, g, d) or not np.isin(x, (0, 1)).all():
        raise ValueError(f'Incomplete or malformed binary panel: {path}')
    if ids.shape != (n,) or len(set(ids.tolist())) != n:
        raise ValueError(f'Invalid row identities: {path}')
    if (c.shape != (d,) or t.shape != (g - d,) or
            not np.array_equal(np.sort(np.concatenate([c, t])), np.arange(g))):
        raise ValueError(f'Overlapping or missing configuration roles: {path}')
    return x, c, t, set(ids.tolist())


def panels(kind, *, shard=0, shards=1):
    """Yield (unit_name, decimal_fold, tr, te, yt, yv) in PRISM order per kind.

    Optional zero-based shards select global panel ordinal modulo shards.
    The full test candidate pool te is for the replay harness only.
    """
    if not 0 <= shard < shards:
        raise ValueError('Require 0 <= shard < shards')
    for row in _records(kind):
        folds = len(_ROLES) if kind == 'tau' else 1
        start = int(row['rep']) * folds
        active = range((shard - start) % shards, folds, shards)
        if not active:
            continue
        fit, c, t, train_ids = _load(row, 'fit')
        test, c2, t2, test_ids = _load(row, 'eval')
        if train_ids & test_ids or not np.array_equal(c, c2) or not np.array_equal(t, t2):
            raise ValueError(f"Inconsistent train/test partition: {row['name']}")
        for j in active:
            if kind == 'tau':
                candidates = np.asarray(_ROLES[j])
                targets = np.setdiff1d(np.arange(8), candidates)
            else:
                candidates, targets = c, t
            tr = np.ascontiguousarray(fit[:, candidates, :], dtype=np.float64)
            te = np.ascontiguousarray(test[:, candidates, :], dtype=np.float64)
            yt = np.ascontiguousarray(fit[:, targets, :].mean(axis=2))
            yv = np.ascontiguousarray(test[:, targets, :].mean(axis=2))
            yield row['name'], str(j), tr, te, yt, yv


def probe_indices(kind, unit_id, split_id, draws=48):
    """PRISM independent test probes, shape (draw, row, candidate, sampled slot)."""
    row = next((r for r in _records(kind) if r['name'] == unit_id), None)
    j = int(split_id)
    if row is None or not 0 <= j < (len(_ROLES) if kind == 'tau' else 1):
        raise ValueError(f'Unknown panel: {kind}, {unit_id}, {split_id}')
    if draws < 1:
        raise ValueError('draws must be positive')
    seed = 905100 + 100 * int(row['rep']) + j + 80000 * (kind == 'tau')
    rng = np.random.default_rng(seed + 9071)
    d = int(row['d'])
    m = 3 if kind == 'prompt' else 2
    # prismscore.py selected rank < m from the same array of uniform draws.
    return rng.random((draws, int(row['test']), d, d)).argsort(axis=3)[..., :m]


def observed(kind, unit_id, split_id, te, draws=48):
    """Gather only the selected binary cells. Average axis -1 for rate features."""
    indices = probe_indices(kind, unit_id, split_id, draws)
    _, n, g, _ = indices.shape
    if te.shape != (n, g, g):
        raise ValueError('Test pool shape differs from the requested panel')
    return np.take_along_axis(te[None], indices, axis=3)
