"""Rank-constrained cross-view prediction on Duin's UCI Multiple Features.

Run python3 run.py in this directory, or pass --archive to use a local ZIP.
Inputs are never extracted. Outputs contain aggregate results only.
"""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import platform
import subprocess
import zipfile
import numpy as np

URL = 'https://archive.ics.uci.edu/static/public/72/multiple+features.zip'
ZIP_SHA = '898a50a7637f1ed5a8cee2493aaa0e7f4d52795c412f59b0969ec7c3046ee7bd'
FILES = {
    'fac': (216, '83be9bc9fd50c6dd0b0532f6b6101956f1cf51c71b33f22d3f0cd2b5befb31b5'),
    'fou': (76, 'd2bed48a4d302efe77bd80d52e16a211e99efe6fee9baf1c28dcc199c43c50ad'),
    'kar': (64, 'db832668544497d0c06a2c1d1bfa0e17ba672812b7cfa6ed19f0941e19e1d7fa'),
    'mor': (6, '8767b326d874f096de06d525a2df4e610f4e9dfe91e29c250d8a3054907e3b61'),
    'pix': (240, '70a1cd033add46614464a8740ddc23c3693765985bde52ccb6b702bff23b64f1'),
    'zer': (47, 'd4a0e302f2f61e823b906f78818c7c0ef078c0bbc23022affd6607d60ecfe4f3'),
}
RANKS = (1, 2, 4, 8, 16)
LAMBDAS = tuple(10.0 ** j for j in range(-6, 3))
NBOOT = 5000

def data(path):
    if path is None:
        raw = subprocess.check_output(['curl', '--silent', '--show-error', '--fail',
                                       '--location', '--retry', '2', URL])
    else:
        raw = path.read_bytes()
    views = {}
    if hashlib.sha256(raw).hexdigest() != ZIP_SHA:
        print("ZIP changed. Verifying all six members individually.")
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        for name, (d, digest) in FILES.items():
            blob = z.read('mfeat-' + name)
            if hashlib.sha256(blob).hexdigest() != digest:
                raise ValueError('unrecognized input ' + name)
            x = np.loadtxt(io.BytesIO(blob))
            assert x.shape == (2000, d) and np.isfinite(x).all()
            views[name] = x
    return views

def split(fold):
    # The published file order is 200 examples of each digit from 0 through 9.
    rng = np.random.default_rng(17413 + fold)
    train, val, test = [], [], []
    for c in range(10):
        rows = 200*c + rng.permutation(200)
        if fold == 0:
            train.extend(rows[:120]); val.extend(rows[120:160]); test.extend(rows[160:])
        elif c//2 == fold - 1:
            test.extend(rows)
        else:
            train.extend(rows[:150]); val.extend(rows[150:])
    assert sorted(train+val+test) == list(range(2000))
    assert [len(train), len(val), len(test)] == [1200, 400, 400]
    return train, val, test

def standardize(x, tr, va, te):
    mu = x[tr].mean(axis=0)
    sd = x[tr].std(axis=0)
    sd[sd == 0] = 1
    return (x[tr + va + te] - mu)/sd

def spectral_basis(t):
    # Leading left singular vectors, in descending order.
    return np.linalg.eigh(t @ t.T)[1][:, ::-1]

def fit_choices(names, lam, eig, v, cross):
    scale = (eig + lam) ** (-0.5)
    t = scale[:, None] * cross
    whiten = v * scale[None, :]
    vs = spectral_basis(t)
    blocks = {}
    for key, cols in names.items():
        sub = t[:, cols]
        basis = spectral_basis(sub)[:, :max(RANKS)]
        blocks[key] = (whiten @ basis, basis.T @ sub)
    # Each pair encodes row x as x @ L, then decodes as (x @ L) @ R.
    # Shared and PCA use a single identical L on all five links.
    common_l, common_r = whiten @ vs, vs.T @ t
    options = {}
    for b in RANKS:
        def shared(k):
            return {key: (common_l[:, :k], common_r[:k, cols])
                    for key, cols in names.items()}
        options['common', b] = shared(b)
        options['broadcast', b] = shared(5*b)
        # Exploratory comparison added after the primary results, see DESIGN.md.
        options['plus', b] = shared(b+1)
        options['edge', b] = {
            key: (l[:, :min(b, r.shape[1])], r[:min(b, r.shape[1]), :])
            for key, (l, r) in blocks.items()}
        options['pca', b] = {
            key: (v[:, :b], scale[:b, None] * t[:b, cols])
            for key, cols in names.items()}
    options['full', 0] = {key: (whiten, t[:, cols]) for key, cols in names.items()}
    return options

def losses(x, y, names, model):
    # Keep paired per-image, per-view losses. Targets already scaled by sqrt(dim).
    return np.column_stack([
        np.square(y[:, cols] - (x @ model[key][0]) @ model[key][1]).sum(1)
        for key, cols in names.items()])

def train_check(x, y, penalty, pair):
    # Check closed-form penalized minimum through discarded singular values.
    l, r = pair
    b = l.shape[1]
    w = l @ r
    n = len(x)
    s = x.T @ x/n + penalty * np.eye(x.shape[1])
    m = x.T @ y/n
    tr = np.linalg.solve(np.linalg.cholesky(s), m)
    min_loss = np.sum(y*y)/n - np.sum(np.linalg.svd(tr, compute_uv=False)[:b]**2)
    obj = np.sum((y - x@w)**2)/n + penalty * np.sum(w*w)
    np.testing.assert_allclose(obj, min_loss, rtol=1e-8, atol=1e-10)

def sheaf_error(x, model):
    err = 0.
    for l, r in model.values():
        # Coordinate form for a clamped Gaussian star, with orthonormal destination U.
        # Orthogonal projection onto the supported subspace, identity on its complement.
        q, _ = np.linalg.qr(r.T, mode='reduced')
        np.testing.assert_allclose(q.T @ q, np.eye(q.shape[1]), atol=1e-11)
        lhs = (x @ l) @ r
        rhs = (x @ (l @ r @ q)) @ q.T
        err = max(err, float(np.max(np.abs(rhs-lhs))))
    return err

def one_source(views, source, fold):
    x = views[source]
    names, targets, p = {}, [], 0
    for key, matrix in views.items():
        if key != source:
            d = matrix.shape[1]
            names[key] = slice(p, p+d)
            p += d
            targets.append(matrix/np.sqrt(d))
    y = np.concatenate(targets, axis=1)
    n, v_end = 1200, 1600
    eig, v = np.linalg.eigh(x[:n].T @ x[:n]/n)
    eig, v = np.maximum(eig[::-1], 0.), v[:, ::-1]
    cross = v.T @ (x[:n].T @ y[:n]/n)
    val_min, selected, lam_min = {}, {}, {}
    for lam in LAMBDAS:
        fits = fit_choices(names, lam, eig, v, cross)
        for key, model in fits.items():
            err = losses(x[n:v_end], y[n:v_end], names, model).mean()
            if key not in val_min or err < val_min[key]:
                val_min[key], selected[key], lam_min[key] = float(err), model, lam
        if fold == 0 and lam == 0.1:
            # Verify training optima using an independent Cholesky whitening.
            for b in [1,4,16]:
                cm, dm = fits['common', b], fits['edge', b]
                left = next(iter(cm.values()))[0]
                right = np.concatenate([r for _, r in cm.values()], axis=1)
                train_check(x[:n], y[:n], lam, (left, right))
                for key, cols in names.items():
                    train_check(x[:n], y[:n, cols], lam, dm[key])
    result = {}
    rows = []
    worst = 0.
    for key, model in selected.items():
        err = losses(x[v_end:], y[v_end:], names, model)
        worst = max(worst, sheaf_error(x[v_end:], model))
        result[key] = err
        rows.append([fold, source, *key, lam_min[key], val_min[key], float(err.mean()),
                     *(float(err[:, list(names).index(k)].mean()) if k in names else ''
                       for k in FILES)])
    result['mean', 0] = np.column_stack([np.sum(y[v_end:, c]**2, axis=1)
                                         for c in names.values()])
    assert worst < 1e-9
    return result, rows, worst

def summary(scores, bootstrap=False):
    # Per-source loss keeps all five recipients on the same test case.
    out = {m: float(scores[m,0].mean()) for m in ('mean','full')}
    if bootstrap:
        rng = np.random.default_rng(17490)
        indices = np.concatenate([40*c + rng.integers(40, size=(NBOOT, 40))
                                  for c in range(10)], axis=1)
    for b in RANKS:
        table = {m: float(scores[m,b].mean()) for m in ('edge','common','pca','broadcast','plus')}
        diff = scores['common',b] - scores['edge',b]   # case x source x recipient
        table['delta'] = float(diff.mean())
        extra = scores['plus',b] - scores['edge',b]
        table['delta_plus'] = float(extra.mean())
        table['source_delta'] = dict(zip(FILES, diff.mean((0,2)).tolist()))
        table['positive_pairs'] = int((diff.mean(0)>1e-12).sum())
        table['negative_pairs'] = int((diff.mean(0)<-1e-12).sum())
        if bootstrap:
            draws = diff.mean((1,2))[indices].mean(1)
            table['ci95'] = np.quantile(draws,[.025,.975]).tolist()
            iter_extra = extra.mean((1,2))[indices].mean(1)
            table['ci95_plus'] = np.quantile(iter_extra,[.025,.975]).tolist()
        out[b] = table
    return out

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--archive', type=Path, help='optional path to UCI ZIP')
    parser.add_argument('--out', type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    raw = data(args.archive)
    out = {'numpy': np.__version__, 'python': platform.python_version(),
           'seed': 17413, 'bootstrap_seed': 17490, 'bootstrap_draws': NBOOT,
           'url': URL, 'sha256': ZIP_SHA, 'ranks': RANKS, 'penalty_grid': LAMBDAS}
    worst = 0.
    shifts, rows = [], []
    for fold in range(6):
        parts = split(fold)
        views = {name: standardize(view, *parts) for name,view in raw.items()}
        pieces = []
        for source in views:
            scores, choices, err = one_source(views, source, fold)
            pieces.append(scores)
            rows.extend(choices)
            worst = max(worst, err)
        combined = {key:np.stack([s[key] for s in pieces], axis=1) for key in pieces[0]}
        out['fold'+str(fold)] = summary(combined, bootstrap=fold==0)
        if fold > 0:
            shifts.append(combined)
        print(f'fold {fold} completed', flush=True)
    out['shift'] = summary({k:np.concatenate([s[k] for s in shifts]) for k in shifts[0]})
    out['max_sheaf_prediction_error'] = worst
    (args.out/'scores.json').write_text(json.dumps(out, indent=2)+'\n')
    with (args.out/'sources.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['fold','source','model','b','lambda','validation','test',*list(FILES)])
        w.writerows(rows)

if __name__ == '__main__':
    main()
