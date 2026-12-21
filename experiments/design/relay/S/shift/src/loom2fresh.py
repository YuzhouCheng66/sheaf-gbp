"""Disjoint answer panels from two previously studied archives. Run in relay/."""
import csv
from hashlib import sha256
import os
from pathlib import Path
from zipfile import ZipFile

import numpy as np


SOURCE = Path('private/form')
DEST = Path('private/loom2')
REPORT = Path('results/shift/loom2-fresh.csv')
KEY = Path('shift/form-key.csv')
BLOCKS, N = 48, 512
KINDS = {'five': (5, 5), 'interest': (6, 4)}
# Frozen entries from form-{fetch,external,panel,reserve,partition}out.sha256.
HASHES = {
    'form-key.csv': '13e38733ddf784a3d82e6a188941d7383ad059b792127e0c9065416b78c0414c',
    'five.zip': 'd19ca933d974c371a48896c7dce61c005780953c21fe88bb9a95382d8ef22904',
    'interest.zip': 'd3d76b9b6e315b0f1d1b558d383c1e6abee8f469cc7ff6d42da8adee1ead3c08',
    'five-train.npz': 'e45a11afda06bc06608e0cee4f6422fe018a34feab61f5e8049b721071ba4029',
    'five-eval.npz': 'ad067f80ed0d0170bcfde9d23ea7b7660e39cb6633773d587d96269dfc3b9d5c',
    'five-mask.npz': '52841d4e090458e1ceb29e84ecdbaf469b8fd70514e2e1904c4a358e2a71aaf5',
    'five-reserve-train.npz': 'afe0e96a257348e8ac287b6933028a7aed5fe604fabe4fa3ac391b2a627d3a7d',
    'five-reserve-eval.npz': '4f871b4ff20cc9e72555496247ce32971fdee7d5f01427f297cdb1a9f1fce710',
    'five-reserve-mask.npz': '1521a4794cb3302d314d91ec268ee13beab578bada3831770f06e29ab2a7f184',
    'interest-train.npz': '46ccee2ea32136f65feddfaaec5ae4f37a252b171fe80fe3cda347680bcb6a67',
    'interest-eval.npz': '61837a5ab6eb71b57e4ee6d49624e5d9a6c21413ada0ce4e31bca969756a0aa7',
    'interest-mask.npz': '01d90f488d5fc808ac7bcc20cba0bc9c3625bdb3f27bb8ebab2393eb09331ba6',
}


def digest(path):
    h = sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def require(ok, label):
    if not ok:
        raise ValueError(label)


def extract(kind):
    import pandas as pd
    five = kind == 'five'
    if five:
        with KEY.open(newline='') as f:
            table = [r for r in csv.DictReader(f) if r['tag'] == kind]
        codes = [r['code'] for r in table]
        key = np.array([int(r['key']) for r in table])
        member = 'IPIP-FFM-data-8Nov2018/data-final.csv'
    else:
        codes = [g + str(j) for g in 'RIASEC' for j in range(1, 9)]
        key = np.ones(len(codes), int)
        member = 'RIASEC_data12Dec2018/data.csv'
    # The time-per-item columns are irrelevant to complete-response identity.
    with ZipFile(SOURCE / (kind + '.zip')) as archive, archive.open(member) as f:
        df = pd.read_csv(f, sep='\t', encoding='latin-1', low_memory=False,
                         usecols=codes + (['dateload', 'IPC'] if five else []))
    keep = np.ones(len(df), bool)
    for col in codes:
        keep &= df[col].isin([1, 2, 3, 4, 5]).to_numpy()
    row = dict(kind=kind, raw=len(df), valid=int(keep.sum()), cutoff='')
    if five:
        df['day'] = pd.to_datetime(df.dateload, errors='coerce').dt.floor('D')
        keep &= (df.IPC.eq(1) & df.day.notna()).to_numpy()
        df = df.loc[keep].sort_values('day', kind='stable')
    else:
        df = df.loc[keep]
    row['filtered'] = len(df)
    df = df.drop_duplicates(subset=codes, keep='first')
    row['unique'] = len(df)
    x = df[codes].to_numpy(dtype=np.int8)
    if five:
        split = df.day.iloc[len(df) // 2]
        row['cutoff'] = str(split.date())
        early = np.flatnonzero((df.day < split).to_numpy())
        late = np.flatnonzero((df.day >= split).to_numpy())
        require((len(x), len(early), len(late), row['cutoff']) ==
                (602468, 300766, 301702, '2017-10-04'), 'Unexpected five chronology')
        old_rng = np.random.default_rng(33171)
        old_rng.shuffle(early)
        old_rng.shuffle(late)
        old = [('five', early[:8192], late[:8192]),
               ('five-reserve', early[8192:10240], late[8192:11264])]
        pools = (early[10240:], late[11264:])
    else:
        require(len(x) == 135313, 'Unexpected interest pool')
        idx = np.random.default_rng(863012).permutation(len(x))
        used = idx[:10240].reshape(32, 320)
        old = [('interest', used[:, :64], used[:, 64:])]
        pools = (idx[10240:],)
    masks, indices = [], []
    for name, tr, te in old:
        for part, ids in [('train', tr), ('eval', te)]:
            with np.load(SOURCE / f'{name}-{part}.npz', allow_pickle=False) as z:
                require(np.array_equal(z['A'], x[ids]), f'{name} {part} identity')
            indices.append(ids.ravel())
        with np.load(SOURCE / f'{name}-mask.npz', allow_pickle=False) as z:
            if five:
                require(np.array_equal(z['key'], key), 'Historical key mismatch')
            masks.append(z['masks' if five else 'A'].astype(bool))
    used = np.concatenate(indices)
    all_ids = np.concatenate([used, *pools])
    require(len(all_ids) == len(x) == len(np.unique(all_ids)), 'Pool partition')
    row.update(old_train=sum(len(v) for v in indices[::2]),
               old_eval=sum(len(v) for v in indices[1::2]))
    return (x > 3) == (key > 0), used, pools, np.concatenate(masks), row


def build(kind):
    g, d = KINDS[kind]
    bits, used, pools, history, row = extract(kind)
    # Encode all 48/50 binary columns without collisions. Never export these codes.
    packed = np.packbits(np.pad(bits, ((0, 0), (0, 64 - bits.shape[1]))), axis=1)
    ids = np.ascontiguousarray(packed).view('<u8').ravel()
    seed = 793102 if kind == 'five' else 793103
    row.update(row_seed=seed, mask_seed=seed+1000, blocks=BLOCKS, train=N,
               test=N, groups=g, slots=d, old_binary_unique=len(np.unique(ids[used])))
    sampling = np.random.default_rng(seed)
    count = BLOCKS*N
    chosen = []
    banned = ids[used]
    for i, pool in enumerate(pools):
        perm = sampling.permutation(pool)
        eligible = perm[~np.isin(ids[perm], banned)]
        first = np.unique(ids[eligible], return_index=True)[1]
        draw = eligible[np.sort(first)]
        needed = count if len(pools) == 2 else count*2
        require(len(draw) >= needed, f'{kind} insufficient eligible answers')
        row[f'pool{i}_size'] = len(pool)
        row[f'pool{i}_eligible'] = len(draw)
        chosen.append(draw[:needed])
        banned = np.concatenate([banned, ids[chosen[-1]]])
    selected = np.concatenate(chosen)
    require(not np.intersect1d(selected, used).size, 'Reused old record')
    require(not np.intersect1d(ids[selected], ids[used]).size, 'Old binary duplicate')
    require(len(np.unique(ids[selected])) == 2*count, 'New binary duplicate')
    row.update(new_unique=2*count, old_overlap=0, binary_overlap=0,
               new_duplicates=0, historical_masks=len(history))
    if kind == 'five':
        require(selected[:count].max() < 300766 <= selected[count:].min(), 'Date leak')
    # Reject whole-form repeats and complements. Group-level subsets may recur.
    rng = np.random.default_rng(seed+1000)
    seen = {v.tobytes() for m in history for v in (m, ~m)}
    masks = np.zeros((BLOCKS, 2*g*d), bool)
    for i in range(BLOCKS):
        while True:
            m = np.zeros((g, 2*d), bool)
            for j in range(g):
                m[j, rng.permutation(2*d)[:d]] = True
            if m.tobytes() not in seen:
                break
        masks[i] = m.ravel()
        seen.update([m.tobytes(), (~m).tobytes()])
    require((masks.reshape(BLOCKS, g, 2*d).sum(axis=2) == d).all(), 'Half form')
    row['mask_sha256'] = sha256(masks.tobytes()).hexdigest()
    def pack(ix):
        x = bits[ix.reshape(BLOCKS, N)]
        a = np.stack([v[:, m] for v, m in zip(x, masks)]).reshape(BLOCKS, N, g, d)
        b = np.stack([v[:, ~m] for v, m in zip(x, masks)]).reshape(BLOCKS, N, g, d)
        return a.astype('u1'), b.mean(axis=3)
    tr, yt = pack(selected[:count])
    te, yv = pack(selected[count:])
    return row, dict(tr=tr, te=te, yt=yt, yv=yv, masks=masks)


def fresh(shard=0, shards=1):
    """Load one disjoint training/evaluation pair for each assigned form."""
    require(0 <= shard < shards, 'Invalid shard')
    with REPORT.open(newline='') as f:
        manifest = {r['kind']: r for r in csv.DictReader(f)}
    for kind, (g, d) in KINDS.items():
        file = DEST / (kind + '.npz')
        require(digest(file) == manifest[kind]['sha256'], 'Fresh archive mismatch')
        with np.load(file, allow_pickle=False) as z:
            tr, te, yt, yv = (z[k] for k in ('tr', 'te', 'yt', 'yv'))
        require(tr.shape == te.shape == (BLOCKS, N, g, d), 'Candidate shape')
        require(yt.shape == yv.shape == (BLOCKS, N, g), 'Target shape')
        for i in range(shard, BLOCKS, shards):
            yield kind, str(i), '0', tr[i].astype(float), te[i].astype(float), yt[i], yv[i]


def main():
    os.umask(0o077)
    DEST.mkdir(mode=0o700, exist_ok=True)
    for fn in [REPORT] + [DEST / (k + '.npz') for k in KINDS]:
        if fn.exists():
            raise FileExistsError(fn)
    for name, expected in HASHES.items():
        path = KEY if name == KEY.name else SOURCE / name
        require(digest(path) == expected, f'Historical input changed: {path}')
    # Check both sets before creating any files.
    pairs = [build(k) for k in KINDS]
    for row, payload in pairs:
        fn = DEST / (row['kind'] + '.npz')
        with fn.open('xb') as f:
            np.savez(f, **payload)
        row['sha256'] = digest(fn)
        print(row['kind'], row['new_unique'], row['sha256'], flush=True)
    with REPORT.open('x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(pairs[0][0]))
        w.writeheader()
        w.writerows(r for r, _ in pairs)


if __name__ == '__main__':
    main()
