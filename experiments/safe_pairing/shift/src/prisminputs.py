"""Build the five legacy PromptEval arrays per subject read by prismpanel.py.
Run from the experiment root. Reads the checked archive locally unless
--download is supplied. No SWE-bench data, model fitting or evaluation.
"""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
from pathlib import Path
import time
from urllib.request import Request, urlopen

import numpy as np
import pyarrow.parquet as pq

BASE = ('https://huggingface.co/datasets/PromptEval/PromptEval_MMLU_correctness/'
        'resolve/1639d5ea14c362f6964f260ae81bd903af760187/')
DEST = Path('private/quest')


def source(row, download):
    name = row['name']
    p = DEST / name
    size = int(row['bytes'])

    def valid(raw):
        return len(raw) == size and sha256(raw).hexdigest() == row['sha256']

    if p.is_file() or not download:
        if not valid(p.read_bytes()):
            raise ValueError(f'Archive mismatch: {name}')
        return
    p.parent.mkdir(parents=True, exist_ok=True)
    for i in range(5):
        req = Request(BASE + name + ('?download=1' if i % 2 else ''),
                      headers={'User-Agent': 'SheafAcademicReplay/1.0'})
        try:
            with urlopen(req, timeout=45) as reply:
                raw = reply.read(size + 1)
            if not valid(raw):
                raise ValueError(f'Archive mismatch: {name}')
            break
        except (OSError, ValueError):
            if i == 4:
                raise
            time.sleep(2 ** i)
    with p.open('xb') as f:
        f.write(raw)


def store(path, **arrays):
    # Existing outputs are checked and never overwritten.
    if path.exists():
        if path.suffix == '.npz':
            with np.load(path, allow_pickle=False) as old:
                for k, v in arrays.items():
                    np.testing.assert_array_equal(old[k], v)
        else:
            np.testing.assert_array_equal(np.load(path, allow_pickle=False), arrays['Y'])
        return
    with path.open('xb') as f:
        if path.suffix == '.npz':
            np.savez(f, **arrays)
        else:
            np.save(f, arrays['Y'], allow_pickle=False)


def build(b, filenames):
    rng = np.random.default_rng(920461+b)
    models = rng.permutation(15)
    slots = rng.permutation(100)[:24]
    blocks = []
    for name in sorted(filenames):
        tab = pq.read_table(DEST / name, use_threads=False)
        if tab.num_rows != 100 or tab.column_names != [
                f'example_{i}' for i in range(tab.num_columns)]:
            raise ValueError(f'Wrong shape or column order: {name}')
        blocks.append(np.stack([col.to_numpy()[slots] for col in tab.columns]))
    index = rng.permutation(len(blocks[0]))
    if len(index) <= 64:
        raise ValueError('No test questions')
    for j, prefix in enumerate(('llm', 'next', 'third')):
        # Concatenate per model as in the first historical split. Preserve
        # the original RNG order and the 64-row training prefix in all splits.
        panel = np.concatenate([a[:, 8*j:8*j+8] for a in blocks], axis=1)[index]
        if not np.isin(panel, [0, 1]).all():
            raise ValueError('Non-binary answer')
        y = panel.astype('u1')
        if j == 0:
            store(DEST / f'llm{b}-train.npz', Y=y[:64], C=np.sort(models[:8]),
                  T=np.sort(models[8:]), repo=np.zeros(15, int), key=np.ones(120),
                  train=index[:64], form=slots[:8])
        else:
            store(DEST / f'{prefix}{b}-train.npy', Y=y[:64])
            store(DEST / f'{prefix}{b}-test.npy', Y=y[64:])
    return len(index)-64


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--download', action='store_true',
                        help='fetch missing manifest entries from the pinned public revision')
    args = parser.parse_args()
    with Path('shift/prompt-files.csv').open(newline='') as f:
        manifest = list(csv.DictReader(f))
    groups = defaultdict(list)
    for row in manifest:
        name = row['name']
        if (name.startswith('/') or name.count('/') != 1 or '..' in name
                or not name.endswith('.parquet')):
            raise ValueError('Invalid relative path')
        groups[name.split('/')[0]].append(name)
    if len(groups) != 57 or any(len(x) != 15 or len(set(x)) != 15 for x in groups.values()):
        raise ValueError('Expected 57 subjects with 15 distinct files each')
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda r: source(r, args.download), manifest))
    total = sum(build(b, groups[t]) for b, t in enumerate(sorted(groups)))
    if total != 10394:
        raise ValueError(f'Unexpected held-out count {total}')
    print('PromptEval inputs verified', len(manifest), len(groups), total)


if __name__ == '__main__':
    main()
