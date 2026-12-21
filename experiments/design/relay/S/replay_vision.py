"""Plan, fetch or replay the vision, uplink and optics experiments.

Without an action flag this only reads metadata and prints the plan.
--fetch is the sole network action. --run requires a new work directory.
"""
import argparse
import ast
import csv
from hashlib import sha256
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import urllib.request

HOME = Path(__file__).resolve().parent
ROOT = HOME if (HOME / 'shift/src').is_dir() else HOME.parent
RESULT = ROOT / 'results/shift'
SOURCE = ROOT / 'shift/src'
LOCKS = {
    'fetchimg': '6191febd8be6fd049cffba284adbca94121c81404638982f2e4b11709d8b2d7e',
    'more': 'ffaf454b78ef46f7d22526edf3426da4b35e934fe7a06aad4252cf6276149373',
    'uplink': '22df559029b64d9ee21076e2f7ffc8f598bab9f298ab0f03a9c07a3cc40ecf31',
    'trace': 'fbf6bb73dde2235e00122db06a438c585f96998d0bf897b81915e561594e130d',
}
# Job label, source module suffix, positional arguments from the successful runs.
def shards(n):
    return [(i, n) for i in range(n)]


FOUR = [(i,) for i in range(4)]
SOLO = [()]
SUITES = {
    'theory': [('axis', 'axis', SOLO), ('decimal', 'precise', SOLO),
               ('optic', 'minimax', SOLO)],
    'linear': [('link', 'link', SOLO), ('image', 'image', shards(2)),
               ('val2', 'validate2', shards(2)), ('extraimg', 'validate2', FOUR[2:]),
               ('check', 'covcheck', shards(2)), ('excheck', 'covcheck', FOUR[2:]),
               ('mix', 'mismatch', shards(4)), ('sweep', 'sweep', shards(4)),
               ('transfer', 'transfer', shards(4)), ('conf', 'confidence', FOUR)],
    'neural': [('extra', 'extra', shards(8)), ('deep', 'deep', shards(6))],
    'timing': [('pipe', 'pipe', FOUR), ('prefix', 'prefix', FOUR),
               ('deadline', 'deadline', FOUR), ('pay', 'pay', shards(4))],
}
# No downloads in a worker, including the historical link preparation script.
# Local socket pairs in the timing tests must remain available.
WORKER = """
import runpy, sys
def offline(event, args):
    if event in ('urllib.Request', 'socket.connect', 'socket.getaddrinfo'):
        raise RuntimeError('External access disabled during replay')
sys.addaudithook(offline)
sys.path.insert(0, 'shift/src')
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name='__main__')
"""


def digest(path):
    h = sha256()
    with path.open('rb') as stream:
        for b in iter(lambda: stream.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def verify(path, expected):
    if not path.is_file() or digest(path) != expected:
        raise ValueError(f'Missing or mismatched file {path}')


def table(tag):
    return Path('results/shift') / f'loom2-{tag}.csv'


def manifests(suites):
    tags = []
    if set(suites) - {'theory'}:
        tags.append('fetchimg')
    if {'linear', 'timing'} & set(suites):
        tags.append('more')
    if 'linear' in suites:
        tags.append('uplink')
    return tags


def objects(tags):
    for tag in tags:
        path = ROOT / table(tag)
        verify(path, LOCKS[tag])
        with path.open(newline='') as f:
            rows = list(csv.DictReader(f))
        if len(rows) != {'fetchimg': 4, 'more': 3, 'uplink': 8}[tag]:
            raise ValueError(tag)
        for r in rows:
            name = Path(r['file']).name
            if not r['source'].startswith('https://') or name in ('', '.', '..'):
                raise ValueError('Invalid input manifest')
            yield name, r['source'], r['sha256']


def fetch(cache, files):
    cache.mkdir(parents=True, exist_ok=True)
    for name, url, expected in files:
        dest = cache / name
        if not dest.exists():
            print('Retrieving', name, flush=True)
            with tempfile.TemporaryDirectory(dir=cache) as td:
                tmp = Path(td) / 'raw'
                with urllib.request.urlopen(url, timeout=180) as src, tmp.open('xb') as out:
                    if not src.geturl().startswith('https://'):
                        raise ValueError('Insecure redirect')
                    for chunk in iter(lambda: src.read(1 << 20), b''):
                        if out.tell() + len(chunk) > 200_000_000:
                            raise ValueError('Oversize response')
                        out.write(chunk)
                verify(tmp, expected)
                os.link(tmp, dest)
        verify(dest, expected)
    print('Verified source objects', len(files))


def sources(jobs):
    pending = {f'loom2{module}' for _, module, _ in jobs}
    found = set()
    while pending:
        module = pending.pop()
        path = SOURCE / (module + '.py')
        tree = ast.parse(path.read_text(encoding='utf-8'))
        found.add(path)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and (node.module or '').startswith('loom2'):
                if SOURCE / (node.module + '.py') not in found:
                    pending.add(node.module)
    return sorted(found)


def outputs(label):
    path = RESULT / f'loom2-{label}out.sha256'
    names = []
    for line in path.read_text().splitlines():
        _, name = line.split()
        rel = Path(name)
        if rel.parent != Path('results/shift') or rel.suffix != '.csv':
            raise ValueError(f'Unexpected output name {name}')
        names.append(rel)
    if not names:
        raise ValueError(f'Empty output list {path}')
    return names


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument('--suites', nargs='+', choices=tuple(SUITES), default=list(SUITES))
    arg.add_argument('--cache', type=Path, help='flat directory of raw source files')
    arg.add_argument('--work', type=Path, help='new directory used only with --run')
    action = arg.add_mutually_exclusive_group()
    action.add_argument('--fetch', action='store_true', help='download missing raw data only')
    action.add_argument('--run', action='store_true', help='compute offline using the cache')
    action.add_argument('--check', action='store_true', help='check source files and archived outputs offline')
    a = arg.parse_args()
    os.umask(0o077)
    if not __debug__:
        arg.error('Please enable Python assertions')
    suites = list(dict.fromkeys(a.suites))
    jobs = [job for s in suites for job in SUITES[s]]
    tags = manifests(suites)
    files = list(objects(tags))
    src = sources(jobs)
    expected = {label: outputs(label) for label, _, _ in jobs}
    for label in expected:
        # Compound manifests also list older data outside this replay's scope.
        # Check the experiment programs used here when the manifests are supplied.
        records = RESULT / f'loom2-{label}code.sha256'
        if records.is_file():
            for line in records.read_text().splitlines():
                h, name = line.split()
                if ROOT / name in src:
                    verify(ROOT / name, h)
    print('Suites', ', '.join(suites), '| stages', len(jobs),
          '| worker invocations', sum(len(z) for _, _, z in jobs),
          '| raw objects', len(files))
    if a.check:
        for label in expected:
            for line in (RESULT / f'loom2-{label}out.sha256').read_text().splitlines():
                h, name = line.split()
                verify(ROOT / name, h)
        if a.cache:
            for name, _, h in files:
                verify(a.cache / name, h)
        print('Archived output digests and local script syntax checked.')
        return
    if not (a.fetch or a.run):
        for label, module, calls in jobs:
            print(label, 'loom2' + module + '.py', len(calls), 'invocations')
        for name, _, _ in files:
            print('cache file', name)
        print('Plan only. No download, file creation or experiments.')
        return
    if files and a.cache is None:
        arg.error('--cache required for selected datasets')
    if a.fetch:
        if files:
            fetch(a.cache.resolve(), files)
        return
    if a.work is None or a.work.exists():
        arg.error('--run requires --work pointing to a directory that does not exist')
    if 'timing' in suites and not sys.platform.startswith('linux'):
        arg.error('Use a Linux host for the timing suite')
    for name, _, h in files:
        verify(a.cache / name, h)
    work = a.work.resolve()
    work.mkdir(parents=True, exist_ok=False)
    for sub in ('results/shift', 'shift/src', 'private/loom2'):
        (work / sub).mkdir(parents=True)
    for path in src:
        shutil.copyfile(path, work / 'shift/src' / path.name)
    for name, _, h in files:
        dest = work / 'private/loom2' / name
        shutil.copyfile(a.cache / name, dest)
        verify(dest, h)
    # Original image metadata are needed by the readers. The trace is recomputed.
    for tag in tags:
        if tag != 'uplink':
            shutil.copyfile(ROOT / table(tag), work / table(tag))
    env = dict(os.environ, PYTHONPATH='', PYTHONOPTIMIZE='', PYTHONDONTWRITEBYTECODE='1')
    for var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        env[var] = '1'
    for label, module, calls in jobs:
        for call in calls:
            print('Running', label, *call, flush=True)
            subprocess.run([sys.executable, '-Bu', '-c', WORKER, f'shift/src/loom2{module}.py',
                            *map(str, call)], cwd=work, env=env, check=True)
        for rel in expected[label]:
            if not (work / rel).is_file() or not (work / rel).stat().st_size:
                raise ValueError(f'No output {rel}')
            if label == 'link':
                verify(work / rel, LOCKS[rel.stem.removeprefix('loom2-')])
    print('Completed. New results are in', work / 'results/shift')


if __name__ == '__main__':
    main()
