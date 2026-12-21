"""Shared-activity HARTH/HAR70+ sequences for a one-packet memory test.

Run from relay/ after the original jndata and jnfix preparation. The labels
serve only to define the benchmark population, fit six source thresholds and
score the receiver. The model sees no subject/domain or activity labels.
"""
import csv
import hashlib
from pathlib import Path
import zipfile

import numpy as np

from jnbase import OUT, ROOT, runs


def _metadata(name):
    with (OUT / ('jn-' + name + '.csv')).open(newline='') as f:
        return list(csv.DictReader(f))


def _segments(x, labels, frames):
    """10 prepared frames per second, except the validation clock anomaly."""
    n = len(x) // frames
    raw = labels[:n * frames * 5].reshape(n, frames * 5)
    eligible = ((raw >= 1) & (raw <= 8)).all(axis=1)
    active = 2 * (raw <= 5).sum(axis=1) >= frames * 5
    feature = x[:n * frames].reshape(n, frames, 6).std(axis=1)
    edges = np.diff(np.r_[0, eligible.astype(np.int8), 0])
    for i, j in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
        # A lagged evaluation needs a valid previous endpoint.
        if j - i >= 2:
            yield feature[i:j], active[i:j, None].astype(float)


def _threshold(x, y):
    """Maximize reduction in training squared error. Ties use the first cut."""
    order = np.argsort(x, kind='stable')
    v = x[order]
    left = np.flatnonzero(v[1:] > v[:-1]) + 1
    if not len(left):
        return float(v[0])
    s = y[order].cumsum()
    gain = (s[left - 1] - left * s[-1] / len(v)) ** 2 / (left * (len(v) - left))
    return float(v[left[gain.argmax()] - 1])


def _subjects(split, lookup, offsets, records):
    source = 'old' if split == 'test' else 'src'
    last = None
    with zipfile.ZipFile(ROOT / (source + '.zip')) as z:
        for person, seg, x in runs(split):
            if person != last:
                if last is not None:
                    yield last, seq
                rec = lookup[person]
                assert rec['dataset'] == source and records[person]['split'] == split
                with z.open(rec['entry']) as f:
                    header = f.readline().decode().strip().split(',')
                    labels = np.loadtxt(f, delimiter=',', usecols=header.index('label'))
                assert len(labels) == int(records[person]['nraw'])
                assert np.isfinite(labels).all() and np.all(labels == np.floor(labels))
                last, seq, end = person, [], 0
            start = offsets[person, seg]
            assert start >= end
            end = start + 5 * len(x)
            assert end <= len(labels)
            seq.extend(_segments(x, labels[start:end], 20 if person == 'S006' else 10))
        if last is not None:
            yield last, seq


def data():
    """Return list of training sequences and (split, subject, sequences) eval."""
    entries = _metadata('source')
    lookup = {Path(r['entry']).stem: r for r in entries}
    records = {r['person']: r for r in _metadata('subjects')}
    offsets = {(r['person'], int(r['seg'])): int(r['offset']) for r in _metadata('runs')}
    assert len(lookup) == len(records) == 40 and lookup.keys() == records.keys()
    for source in ['src', 'old']:
        with (ROOT / (source + '.zip')).open('rb') as f:
            digest = hashlib.file_digest(f, 'sha256').hexdigest()
        assert {r['sha'] for r in entries if r['dataset'] == source} == {digest}

    def subjects(split, expected):
        people = list(_subjects(split, lookup, offsets, records))
        assert len(people) == len({p for p, seq in people if seq}) == expected
        return people

    train = [s for _, seq in subjects('train', 16) for s in seq]
    x = np.concatenate([a for a, _ in train])
    y = np.concatenate([b for _, b in train])[:, 0]
    assert y.min() == 0 and y.max() == 1
    thresholds = np.array([_threshold(v, y) for v in x.T])

    def encode(seq):
        return [((a > thresholds).astype(int), b) for a, b in seq]

    evaluation = [(split, p, encode(seq)) for split, n in [('val', 6), ('test', 18)]
                  for p, seq in subjects(split, n)]
    assert len(x) + sum(len(a) for _, _, seq in evaluation for a, _ in seq) <= 200_000
    return encode(train), evaluation
