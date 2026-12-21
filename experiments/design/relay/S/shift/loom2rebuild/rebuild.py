"""Portable, opt-in data intake and strict replay of rank-preview inputs.

check inspects package metadata offline. Only fetch requests network access.
build accepts an already populated raw cache. verify checks all chosen outputs.
"""
import argparse
import ast
from collections import Counter
import csv
from hashlib import sha256
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
HISTORY = HERE / 'historical'
REF = HERE / 'reference'
SRC = HERE.parent / 'src'
GROUPS = ('forms', 'probes', 'network', 'mfeat')


def digest(path):
    h = sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def check(path, expected):
    if not path.is_file() or digest(path) != expected:
        raise ValueError('Missing or different file: ' + str(path))


def relative(name):
    p = Path(name)
    if p.is_absolute() or '..' in p.parts or p.parts[0] not in ('private', 'results'):
        raise ValueError('Unsafe path in manifest')
    return p


def read(name):
    with name.open(newline='') as f:
        return list(csv.DictReader(f))


def category(path):
    s = str(path)
    if s.startswith(('private/form/', 'private/loom2/five', 'private/loom2/interest',
                     'results/shift/loom2-fresh')):
        return 'forms'
    if s.startswith(('private/prism/', 'results/shift/prism-panel')):
        return 'probes'
    if s.startswith(('private/jo/', 'private/loom2/office', 'results/shift/loom2-office')):
        return 'network'
    if s == 'private/ic/mfeat.zip':
        return 'mfeat'
    raise ValueError('Unmapped input: ' + s)


def metadata():
    check(HERE / 'inputs.csv', '28fae73ef2e551b61279c5154d2ecaf1df481049412592c30d6028a6fc8ffb8b')
    check(HISTORY / 'jobase.py', '950af7f9d59728e0c2a3dc3e49f52174fa3d31453a7629499663614f5bde342e')
    check(REF / 'jo-fetchout.sha256', 'f1b76a5dd44259940404cf6a8cb6dbd3faf4666a30584b4efff96fae15d50398')
    check(REF / 'jo-source.csv', '75544ac89a0e9cbfd98b74c5a584eaf36071a88bd88a4196c6d2be06d2dc79d0')
    check(HISTORY / 'form-key.csv', '13e38733ddf784a3d82e6a188941d7383ad059b792127e0c9065416b78c0414c')
    check(REF / 'loom2-input.sha256', '5afdec3e1d785be8bbb67719ac13828352c6fb7e414f40bf9a398dc86aae4333')
    check(REF / 'loom2-fresh.sha256', 'e89605eab0c14df6dd3c59e042de497bca7f0b7d7a8b82f0355abd5932c21e67')
    rows = read(HERE / 'inputs.csv')
    assert Counter(r['group'] for r in rows) == dict(forms=3, probes=882, network=5, mfeat=1)
    assert len({relative(r['path']) for r in rows}) == len(rows)
    assert all(r['url'].startswith('https://') and re.fullmatch('[0-9a-f]{64}', r['sha256']) for r in rows)
    raw = {Path(r['path']): r['sha256'] for r in rows}
    locks = {}
    for name in ('loom2-input.sha256', 'loom2-fresh.sha256'):
        for line in (REF / name).read_text().splitlines():
            h, p = line.split()
            locks[relative(p)] = h
    assert len(locks) == 140
    for name, value in [('fresh', '3c61d5b9ce62d317d5b6f00a33bf31764923e348cea48bcf7a90540b7577d60a'),
                        ('office', 'ec02cae802c53b1bb5ba4fe233bc9b9d872ca9cc67eaf76a25bd0ab8a53138ed')]:
        path = 'loom2-' + name + '.csv'
        check(REF / path, value)
        locks[Path('results/shift') / path] = value
    for row in read(REF / 'loom2-fresh.csv'):
        locks[Path('private/loom2') / (row['kind'] + '.npz')] = row['sha256']
    locks[Path('private/loom2/office.gz')] = read(REF / 'loom2-office.csv')[0]['sha256']
    check(REF / 'prism-panel.csv', locks[Path('results/shift/prism-panel.csv')])
    for row in read(REF / 'prism-panel.csv'):
        for part in ('fit', 'eval'):
            assert locks[Path('private/prism') / (row['tag'] + row['rep'] + '-' + part + '.npz')] == row[part]
    for path, expected in locks.items():
        category(path)
        if path in raw:
            assert raw[path] == expected
    return rows, locks


def fetch(row, work):
    path = work / row['path']
    if path.exists():
        check(path, row['sha256'])
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    limit = int(row['bytes'] or 50_000_000)
    for retry in range(5):
        url = row['url']
        if url.endswith('.parquet') and retry % 2:
            url += '?download=1'
        try:
            with tempfile.TemporaryDirectory(dir=path.parent) as d:
                tmp = Path(d) / 'source'
                req = Request(url, headers={'User-Agent': 'AcademicReproduction/1.0'})
                with urlopen(req, timeout=120) as response, tmp.open('xb') as f:
                    size = 0
                    while True:
                        data = response.read(1 << 20)
                        if not data:
                            break
                        size += len(data)
                        if size > limit:
                            raise ValueError('Oversized source: ' + row['path'])
                        f.write(data)
                check(tmp, row['sha256'])
                os.link(tmp, path)
            return
        except OSError:
            if retry == 4:
                raise
            time.sleep(2 ** retry)


def install(src, dest):
    if dest.exists():
        check(dest, digest(src))
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    with src.open('rb') as a, dest.open('xb') as b:
        shutil.copyfileobj(a, b)


def run(script, stage):
    subprocess.run([sys.executable, '-B', str(script)], cwd=stage, check=True)


def build(group, rows, locks, work):
    # Only validated outputs leave staging. Never overwrite an earlier fit.
    with tempfile.TemporaryDirectory(dir=work) as d:
        stage = Path(d)
        (stage / 'results/shift').mkdir(parents=True)
        for r in rows:
            if r['group'] == group:
                p = stage / r['path']
                p.parent.mkdir(parents=True, exist_ok=True)
                p.symlink_to(work / r['path'])
        if group == 'forms':
            install(HISTORY / 'form-key.csv', stage / 'shift/form-key.csv')
            for s in ('formpanel', 'formreserve', 'formpartition'):
                run(HISTORY / (s + '.py'), stage)
            run(SRC / 'loom2fresh.py', stage)
        if group == 'network':
            # office.gz already passed its raw checksum, so this script reads locally.
            run(SRC / 'loom2office.py', stage)
        if group == 'probes':
            run(HERE / 'panels.py', stage)
        chosen = [p for p in locks if category(p) == group]
        for p in chosen:
            check(stage / p, locks[p])
        for p in chosen:
            if not (stage / p).is_symlink():
                install(stage / p, work / p)
        print('Verified and installed', group, len(chosen))


def main():
    if not __debug__:
        raise RuntimeError('Assertions required. Do not use -O.')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('check', 'fetch', 'build', 'verify'))
    parser.add_argument('--work', type=Path)
    parser.add_argument('--groups', nargs='+', choices=GROUPS, default=GROUPS)
    args = parser.parse_args()
    os.umask(0o077)
    rows, locks = metadata()
    selected = [r for r in rows if r['group'] in args.groups]
    outputs = {p: h for p, h in locks.items() if category(p) in args.groups}
    scripts = sorted(SRC.glob('loom2*.py'))
    if args.action == 'check':
        for path in sorted(HERE.glob('*.py')) + sorted(HISTORY.glob('*.py')) + scripts:
            ast.parse(path.read_text(), filename=path.name)
        print('Offline metadata check', len(selected), 'source objects,', len(outputs), 'locked input files.')
        print('Sibling experiment programs found', len(scripts))
        return
    if args.work is None:
        parser.error('--work is required for intake and verification')
    work = args.work.resolve()
    if work == HERE.parent.parent or work.is_relative_to(HERE.parent):
        parser.error('Choose a separate replay directory, outside the source tree.')
    if args.action == 'verify':
        for path, expected in outputs.items():
            check(work / path, expected)
        print('Verified', len(outputs), 'experiment input files')
        return
    work.mkdir(parents=True, exist_ok=True)
    if args.action == 'fetch':
        for i, row in enumerate(selected, 1):
            fetch(row, work)
            if i % 25 == 0 or i == len(selected):
                print('Checked sources', i, '/', len(selected), flush=True)
        return
    for r in selected:
        check(work / r['path'], r['sha256'])
    if not {'loom2fresh.py', 'loom2office.py', 'loom2net.py'} <= {p.name for p in scripts}:
        raise FileNotFoundError('Retain the sibling shift/src/loom2*.py files from this release.')
    for p in scripts:
        install(p, work / 'shift/src' / p.name)
    install(HISTORY / 'jobase.py', work / 'shift/src/jobase.py')
    install(HISTORY / 'form-key.csv', work / 'shift/form-key.csv')
    for name in ('loom2-input.sha256', 'loom2-fresh.sha256'):
        install(REF / name, work / 'shift' / name)
    (work / 'results/shift').mkdir(parents=True, exist_ok=True)
    if 'network' in args.groups:
        for name in ('jo-fetchout.sha256', 'jo-source.csv'):
            install(REF / name, work / 'results/shift' / name)
    for group in dict.fromkeys(args.groups):
        build(group, selected, outputs, work)


if __name__ == '__main__':
    main()
