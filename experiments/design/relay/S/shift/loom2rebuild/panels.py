"""Reconstruct only the 60 retained panels. Run through rebuild.py in staging."""
from collections import defaultdict
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

BASE = Path(__file__).resolve().parent
P = Path('private/prism')
Q = Path('private/quest')
T = Path('private/intake')


def read(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def save(row, x, candidates, targets, cost, ids):
    n = int(row['n'])
    assert len(x) == n + int(row['test']) and np.isin(x, [0, 1]).all()
    assert len(set(ids)) == len(ids)
    for part, take in [('fit', slice(n)), ('eval', slice(n, None))]:
        path = P / (row['tag'] + row['rep'] + '-' + part + '.npz')
        with path.open('xb') as f:
            # Array order and dtypes match the archive writer.
            np.savez(f, X=x[take].astype('u1'), C=candidates, T=targets,
                     cost=cost[take], idx=np.array(ids)[take])
        if sha256(path.read_bytes()).hexdigest() != row[part]:
            raise ValueError('Derived file differs from reference: ' + path.name)


def prompt(row, files):
    assert len(files) == 15
    rng = np.random.default_rng(920461 + int(row['rep']))
    roles = rng.permutation(15)
    slots = rng.permutation(100)
    assert slots[24:32].tolist() == list(map(int, row['form'].split()))
    arrays = []
    for name in sorted(files):
        table = pq.read_table(name, use_threads=False)
        assert table.num_rows == 100
        assert table.column_names == ['example_' + str(i) for i in range(table.num_columns)]
        arrays.append(np.stack([column.to_numpy()[slots[:32]] for column in table.columns], 0))
    x = np.stack(arrays, 1)
    ids = rng.permutation(len(x))
    save(row, x[ids, :, 24:32], np.sort(roles[:8]), np.sort(roles[8:]),
         np.zeros((len(x), 0)), ids)


def numeric_rows(path, expected):
    # Reproduce the historical round trip through a numeric CSV, entirely in memory.
    simulations = json.loads(path.read_bytes())['simulations']
    buf = StringIO(newline='')
    writer = csv.writer(buf)
    writer.writerow('task trial seed reward agent user'.split())
    for v in simulations:
        writer.writerow([v['task_id'], v['trial'], v.get('seed'),
                         (v.get('reward_info') or {}).get('reward'),
                         v.get('agent_cost'), v.get('user_cost')])
    if sha256(buf.getvalue().encode()).hexdigest() != expected:
        raise ValueError('Extracted fields differ: ' + path.name)
    buf.seek(0)
    return list(csv.DictReader(buf))


def tau(row, digests):
    groups = list(map(int, row['form'].split()))
    assert len(groups) == 8
    base = {}
    for g, team in enumerate(groups):
        path = T / ('tau-' + str(team) + '.json')
        for record in numeric_rows(path, digests[path]):
            task, j = record['task'], int(record['trial'])
            assert 0 <= j < 4
            if task not in base:
                base[task] = np.full((8, 4, 3), np.nan)
            base[task][g, j] = [float(record['reward'] or 'nan'),
                                float(record['agent'] or 'nan') + float(record['user'] or 'nan'),
                                float(record['seed'] or 'nan')]
    split = json.loads((T / (row['name'] + '.json')).read_bytes())
    tr, te = (set(map(str, split[k])) for k in ('train', 'test'))
    assert not tr & te and tr | te == set(map(str, split['base'])) == set(base)
    ok = {k for k, v in base.items() if np.isin(v[:, :, 0], [0., 1.]).all()}
    assert len(ok & tr) == int(row['n'])
    ids = sorted(ok & tr) + sorted(ok & te)
    matrix = np.stack([base[i] for i in ids])
    save(row, matrix[:, :, :, 0], np.arange(4), np.arange(4, 8), matrix[:, :, :, 1], ids)


def main():
    P.mkdir(parents=True, exist_ok=False)
    files = defaultdict(list)
    digests = {}
    for source in read(BASE / 'inputs.csv'):
        path = Path(source['path'])
        if path.suffix == '.parquet':
            files[path.parent.name].append(path)
        elif source['numeric_csv_sha256']:
            digests[path] = source['numeric_csv_sha256']
    rows = read(BASE / 'reference/prism-panel.csv')
    assert len(files) == 57 and len(digests) == 24 and len(rows) == 60
    for row in rows:
        if row['tag'] == 'tau':
            tau(row, digests)
        else:
            assert row['tag'] == 'llm' and sorted(files)[int(row['rep'])] == row['name']
            prompt(row, files[row['name']])
    # Restore the public lookup table only after all 120 regenerated arrays match.
    with Path('results/shift/prism-panel.csv').open('xb') as f:
        f.write((BASE / 'reference/prism-panel.csv').read_bytes())
    print('All 60 panels reproduced byte for byte.')


if __name__ == '__main__':
    main()
