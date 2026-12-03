"""l9_heads.py (Claude, 2026-12-03): ladder L9 (pre-registration D8-99): a factor graph over text answers, trained and evaluated offline on a cache.
Variables: one real "correctness score" theta_c per distinct candidate answer of a question and one gauge offset b_i per agent. Factors (all Gaussian):
  E(theta, b) = 1/2 lambda0 sum_c theta_c^2 + 1/2 kappa sum_i b_i^2 + 1/2 sum_f sum_{i,c} w^f_ic (s^f_ic - theta_c - b_i)^2 + 1/2 sum_{i,q=(a,b)} u_iq (d_iq - (theta_a - theta_b))^2
with lambda0 = 1, unary families f in {u = the verifier, u2 = a second unary evaluator} and the pairwise comparator p. The precisions come from small heads
on the hidden state at the position where the score was read; the heads are trained end to end through the exact Gaussian solve with a listwise loss.
  cache        write_cache / load_cache / check_cache / layout_rows (index_<split>.json + feats_<split>.npz, the format in the brief of 2026-12-03)
  inference    fg_solve (exact, batched, padded) and gbp (scalar Gaussian belief propagation on the same graph; must agree with fg_solve)
  models       FGHeads (homoscedastic: exp(g_family); heteroscedastic: exp(g_family + MLP_family(hidden))), SetComparator (structure-free control)
  arms         SUM, FG-U-hom, FG-U-het, FG-U2-hom, FG-UP-hom, FG-UP-het, FG-U2P-het, SET (arms whose families are not in the cache are skipped)
  CLI          python l9_heads.py --ext DIR --train-split heads --eval-splits val,fresh --out DIR --seed 342101 [--arms a,b] [--epochs 40] [--no-none]
               [--mean-head] [--device cpu|cuda] -> results.json, picks.json, log.txt in --out (never overwritten)
Cache format, one pair of files per split (heads / val / fresh ...):
  index_<split>.json  {"n_agents": N, "seed", "split", "d", "families": subset of ["u", "u2", "p"], "rows": [{"id", "gold", "owner": "agent<i>" | "none",
                      "informed": [agents holding a gold paragraph], "union": [K candidates], "labels": [K floats, 1.0 = exact match], "tops": [N indices into
                      union], "K", "u_off", "c_off", "pairs": [[a, b] ...] all a < b, "p_off"}]}
  feats_<split>.npz   u_s f32 [U] verifier log-odds, item (row, agent i, candidate c) at u_off + i*K + c; u_h f16 [U, d] its hidden state; u0_s f32 [C] the
                      no-document prior score, item c_off + c; optional u2_s, u2_h (same layout); optional p_d f32 [P, 2] comparator logit(A) - logit(B),
                      column 0 = a shown as A, column 1 = b shown as A, item (row, agent i, pair q) at p_off + i*Q + q; p_h f16 [P, 2, d].
  The difference in favour of a over b is d = (p_d[:, 0] - p_d[:, 1]) / 2; "order inconsistent" = both columns have the same sign.
Dependencies: numpy and torch only. Design memo: claude_handoff/analysis_20261203/task2_factor_graph_design.md (sections 3 and 4).
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import platform
import sys
import time
from collections import namedtuple
sys.dont_write_bytecode = True
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as Fn  # noqa: E402

BATCH = 'L9'
PREREG = 'D8-99'
FAMILIES = ('u', 'u2', 'p')                      # u = verifier, u2 = second unary evaluator (same layout as u), p = pairwise comparator
ARMS = ('SUM', 'FG-U-hom', 'FG-U-het', 'FG-U2-hom', 'FG-UP-hom', 'FG-UP-het', 'FG-U2P-het', 'SET')
ARM_DEF = {'FG-U-hom': (('u',), False), 'FG-U-het': (('u',), True), 'FG-U2-hom': (('u', 'u2'), False), 'FG-UP-hom': (('u', 'p'), False),
           'FG-UP-het': (('u', 'p'), True), 'FG-U2P-het': (('u', 'u2', 'p'), True)}                 # arm -> (families, heteroscedastic)
LAMBDA0 = 1.0                                    # the prior precision of theta fixes the scale gauge of (w, u, kappa)
LOG_CLAMP = 12.0                                 # safety clamp of every learned log-precision / log-temperature
DTYPES = dict(u_s=np.float32, u_h=np.float16, u0_s=np.float32, u2_s=np.float32, u2_h=np.float16, p_d=np.float32, p_h=np.float16)
ROW_KEYS = ('id', 'gold', 'owner', 'informed', 'union', 'labels', 'tops', 'K', 'u_off', 'c_off', 'pairs', 'p_off')
DEFAULTS = dict(epochs=40, batch=256, lr=1e-3, lr_scalar=1e-2, wd=1e-2, patience=6, beta=0.01, holdout=0.15, n_boot=2000, gbp_n=200)
BOOT_SEED = 0                                    # the paired bootstrap always uses the same resamples


def utc():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


class Log:
    """stdout + <out>/log.txt, UTC stamped"""

    def __init__(self, path=None):
        self.path = path
        if path:
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

    def __call__(self, msg):
        line = f'{utc()} {msg}'
        print(line, flush=True)
        if self.path:
            with open(self.path, 'a', encoding='utf-8') as fh:
                fh.write(line + '\n')


def jdump(obj, path):
    with open(path + '.tmp', 'w', encoding='utf-8') as fh:
        json.dump(obj, fh, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))
    os.replace(path + '.tmp', path)


def rnd(x, k=4):
    return None if x is None or not np.isfinite(x) else round(float(x), k)


# ================================================================ cache: index_<split>.json + feats_<split>.npz
def all_pairs(K):
    return [[a, b] for a in range(K) for b in range(a + 1, K)]


def layout_rows(rows, n_agents):
    """fill K, pairs, u_off, c_off, p_off of every row in list order (rows need 'union'); returns the array lengths (U, C, P).
    Item addressing: unary (row r, agent i, candidate c) at u_off + i*K + c; candidate c at c_off + c; pair (row r, agent i, pair q) at p_off + i*Q + q."""
    U = C = P = 0
    for r in rows:
        K = len(r['union'])
        r.update(K=K, pairs=all_pairs(K), u_off=U, c_off=C, p_off=P)
        U, C, P = U + n_agents * K, C + K, P + n_agents * len(r['pairs'])
    return U, C, P


def _tiles(offs, sizes, total, what):
    """the non-empty blocks [off, off + size) must tile [0, total) exactly (no gap, no overlap)"""
    offs, sizes = np.asarray(offs, dtype=np.int64), np.asarray(sizes, dtype=np.int64)
    if int(sizes.sum()) != int(total):
        raise ValueError(f'{what}: the rows need {int(sizes.sum())} items, the array holds {int(total)}')
    o, z = offs[sizes > 0], sizes[sizes > 0]
    order = np.argsort(o, kind='stable')
    exp = np.concatenate([[0], np.cumsum(z[order])[:-1]]).astype(np.int64) if len(o) else o
    if not np.array_equal(o[order], exp):
        bad = int(np.flatnonzero(o[order] != exp)[0])
        raise ValueError(f'{what}: the offsets do not tile the array (sorted block {bad}: offset {int(o[order][bad])}, expected {int(exp[bad])})')


def check_cache(index, arrays, deep=True):
    """validate one split: families against arrays, every row, array shapes and the offsets; deep = also that every value is finite. Raises ValueError."""
    N, d, fams, rows = int(index['n_agents']), int(index['d']), list(index['families']), index['rows']
    if N < 1 or d < 1:
        raise ValueError(f'n_agents {N} / d {d} must be positive')
    if 'u' not in fams or len(set(fams)) != len(fams) or any(f not in FAMILIES for f in fams):
        raise ValueError(f'families {fams}: must hold "u" and be a subset of {FAMILIES}')
    need = ['u_s', 'u_h', 'u0_s'] + (['u2_s', 'u2_h'] if 'u2' in fams else []) + (['p_d', 'p_h'] if 'p' in fams else [])
    for k in need:
        if k not in arrays:
            raise ValueError(f'array {k} is missing (families {fams})')
    for k in ('u2_s', 'u2_h', 'p_d', 'p_h'):
        if k in arrays and k not in need:
            raise ValueError(f'array {k} is present but its family is not in families {fams}')
    seen, Ks, Qs = set(), [], []
    for j, r in enumerate(rows):
        miss = [k for k in ROW_KEYS if k not in r]
        if miss:
            raise ValueError(f'row {j}: keys {miss} are missing')
        K = int(r['K'])
        if K < 1 or len(r['union']) != K or len(r['labels']) != K:
            raise ValueError(f'row {j} ({r["id"]}): K {K} but {len(r["union"])} candidates and {len(r["labels"])} labels')
        if len(r['tops']) != N or any(not 0 <= int(t) < K for t in r['tops']):
            raise ValueError(f'row {j} ({r["id"]}): tops {r["tops"]} must be {N} indices into the union of {K}')
        if any(not 0 <= int(i) < N for i in r['informed']):
            raise ValueError(f'row {j} ({r["id"]}): informed {r["informed"]} out of range for {N} agents')
        if sorted([int(a), int(b)] for a, b in r['pairs']) != all_pairs(K):
            raise ValueError(f'row {j} ({r["id"]}): pairs must be all unordered pairs a < b of {K} candidates')
        if r['id'] in seen:
            raise ValueError(f'row {j}: duplicate id {r["id"]}')
        seen.add(r['id'])
        Ks.append(K)
        Qs.append(len(r['pairs']))
    Ks, Qs = np.asarray(Ks, dtype=np.int64), np.asarray(Qs, dtype=np.int64)
    U, C, P = N * int(Ks.sum()), int(Ks.sum()), N * int(Qs.sum())
    shapes = dict(u_s=(U,), u_h=(U, d), u0_s=(C,), u2_s=(U,), u2_h=(U, d), p_d=(P, 2), p_h=(P, 2, d))
    for k in need:
        if tuple(arrays[k].shape) != shapes[k]:
            raise ValueError(f'{k}: shape {tuple(arrays[k].shape)}, the rows need {shapes[k]}')
    _tiles([r['u_off'] for r in rows], N * Ks, U, 'u_off')
    _tiles([r['c_off'] for r in rows], Ks, C, 'c_off')
    if 'p' in fams:
        _tiles([r['p_off'] for r in rows], N * Qs, P, 'p_off')
    if deep:
        for k in need:
            if not np.isfinite(arrays[k]).all():
                raise ValueError(f'{k} holds non-finite values (a float16 overflow of a hidden state shows up here)')


def cache_paths(cache_dir, split):
    return os.path.join(cache_dir, f'index_{split}.json'), os.path.join(cache_dir, f'feats_{split}.npz')


def write_cache(cache_dir, split, meta, rows, arrays, overwrite=False):
    """write index_<split>.json and feats_<split>.npz atomically (temporary files, then os.replace; the index last).
    meta: n_agents, seed, d (+ optionally families, checked against the arrays, + any extra keys, kept); rows: the row dicts (layout_rows fills the offsets);
    arrays: u_s [U], u_h [U, d], u0_s [C], optional u2_s [U], u2_h [U, d], p_d [P, 2], p_h [P, 2, d]; cast to float32 (scores) / float16 (hidden states)."""
    ip, fp = cache_paths(cache_dir, split)
    if not overwrite and (os.path.exists(ip) or os.path.exists(fp)):
        raise FileExistsError(f'{ip} or {fp} exists (never overwrite)')
    with np.errstate(over='ignore'):
        arrs = {k: np.asarray(v, dtype=DTYPES.get(k)) for k, v in arrays.items() if v is not None}
    fams = ['u'] + (['u2'] if 'u2_s' in arrs or 'u2_h' in arrs else []) + (['p'] if 'p_d' in arrs or 'p_h' in arrs else [])
    if meta.get('families') is not None and sorted(meta['families']) != sorted(fams):
        raise ValueError(f'meta families {meta["families"]} but the arrays give {fams}')
    index = dict(meta)
    index.update(n_agents=int(meta['n_agents']), seed=int(meta['seed']), split=str(split), d=int(meta['d']), families=fams, rows=rows)
    check_cache(index, arrs, deep=True)
    os.makedirs(cache_dir, exist_ok=True)
    tag = f'.tmp{os.getpid()}'
    with open(fp + tag, 'wb') as fh:
        np.savez(fh, **arrs)
    with open(ip + tag, 'w', encoding='utf-8') as fh:
        json.dump(index, fh, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))
    os.replace(fp + tag, fp)
    os.replace(ip + tag, ip)
    return ip, fp


class Cache:
    """one split of the cache: .index (the json dict), .rows, .arrays (name -> numpy; hidden states stay float16), .n_agents, .d, .families, .split, .seed"""

    def __init__(self, index, arrays):
        self.index, self.rows, self.arrays = index, index['rows'], arrays
        self.n_agents, self.d, self.families, self.split, self.seed = int(index['n_agents']), int(index['d']), list(index['families']), index['split'], index.get('seed')

    def __len__(self):
        return len(self.rows)


def load_cache(cache_dir, split, check=True):
    """read one split into a Cache; check = validate it like write_cache does (rows, shapes, offsets, finite values), also for a cache written by another script"""
    ip, fp = cache_paths(cache_dir, split)
    with open(ip, encoding='utf-8') as fh:
        index = json.load(fh)
    with np.load(fp) as z:
        arrays = {k: z[k] for k in z.files}
    if index.get('split') != split:
        raise ValueError(f'{ip}: split {index.get("split")!r}, expected {split!r}')
    if check:
        check_cache(index, arrays, deep=True)
    return Cache(index, arrays)


class Split:
    """a loaded split with the padded per-question arrays (numpy, CPU) and the batching code.
    lab / cm [n, Kg] labels and candidate mask, pa / pb / qm [n, Qg] pair endpoints and pair mask, inf [n, N] informed agents, tops [n, N]."""

    def __init__(self, cache):
        self.cache, self.name, self.N, self.d, self.fams = cache, cache.split, cache.n_agents, cache.d, tuple(cache.families)
        rows = cache.rows
        self.n = n = len(rows)
        if n == 0:
            raise ValueError(f'split {self.name} is empty')
        self.ids = [r['id'] for r in rows]
        self.K = np.asarray([r['K'] for r in rows], dtype=np.int64)
        self.Q = self.K * (self.K - 1) // 2
        self.Kg, self.Qg = int(self.K.max()), int(self.Q.max())
        self.u_off, self.c_off, self.p_off = (np.asarray([r[k] for r in rows], dtype=np.int64) for k in ('u_off', 'c_off', 'p_off'))
        self.lab, self.cm = np.zeros((n, self.Kg), dtype=np.float32), np.arange(self.Kg)[None, :] < self.K[:, None]
        self.pa, self.pb = np.zeros((n, self.Qg), dtype=np.int64), np.zeros((n, self.Qg), dtype=np.int64)
        self.qm = np.arange(self.Qg)[None, :] < self.Q[:, None]
        self.inf, self.tops = np.zeros((n, self.N), dtype=bool), np.zeros((n, self.N), dtype=np.int64)
        for j, r in enumerate(rows):
            self.lab[j, :r['K']] = r['labels']
            self.inf[j, np.asarray(r['informed'], dtype=np.int64)] = True
            self.tops[j] = r['tops']
            if r['pairs']:
                pq = np.asarray(r['pairs'], dtype=np.int64)
                self.pa[j, :len(pq)], self.pb[j, :len(pq)] = pq[:, 0], pq[:, 1]
        self.pos = (self.lab > 0.5) & self.cm
        self._dense = {}

    @staticmethod
    def _flat(off, size, N, width):
        """block b stores N * size[b] items agent-major at off[b]; returns (src = index into the cache array, dst = index into a flattened padded [B, N, width])"""
        reps = N * size
        j = np.arange(int(reps.sum())) - np.repeat(np.cumsum(reps) - reps, reps)
        sz = np.maximum(np.repeat(size, reps), 1)
        return np.repeat(off, reps) + j, (np.repeat(np.arange(len(size)), reps) * N + j // sz) * width + j % sz

    def batch(self, idx, fams=('u',), h_fams=(), device='cpu'):
        """the padded batch of the questions idx (K = the largest K in the batch, Q = the largest number of pairs, M / Mp = the real unary / pair items):
        cmask bool [B, K], labels f32 [B, K], informed bool [B, N], tops i64 [B, N], u0 f32 [B, K], s[f] f32 [B, N, K] (0 on padding) for unary f in fams,
        h[f] f32 [M, d] for unary f in h_fams with u_dst i64 [M] = the flat index of every real item in [B * N * K] (u_src: the same items in the cache),
        pa, pb i64 [B, Q] (0 on padding), qmask bool [B, Q]; with 'p' in fams: p_d f32 [B, N, Q, 2], p_dst i64 [Mp] (flat into [B * N * Q]), h['p'] f32 [Mp, 2, d]."""
        idx, A, N = np.asarray(idx, dtype=np.int64), self.cache.arrays, self.N
        B, K, Q = len(idx), self.K[idx], self.Q[idx]
        Km, Qm = int(K.max()), (int(Q.max()) if 'p' in fams else 0)

        def t(a):
            return torch.from_numpy(np.ascontiguousarray(a)).to(device)
        u_src, u_dst = self._flat(self.u_off[idx], K, N, Km)
        c_src, c_dst = self._flat(self.c_off[idx], K, 1, Km)
        u0 = np.zeros(B * Km, dtype=np.float32)
        u0[c_dst] = A['u0_s'][c_src]
        bt = dict(B=B, N=N, K=Km, Q=Qm, idx=idx, cmask=t(self.cm[idx, :Km]), labels=t(self.lab[idx, :Km]), informed=t(self.inf[idx]), tops=t(self.tops[idx]),
                  u0=t(u0).view(B, Km), u_src=u_src, u_dst=t(u_dst), pa=t(self.pa[idx, :Qm]), pb=t(self.pb[idx, :Qm]), qmask=t(self.qm[idx, :Qm]), s={}, h={})
        for f in fams:
            if f == 'p':
                continue
            s = np.zeros(B * N * Km, dtype=np.float32)
            s[u_dst] = A[f + '_s'][u_src]
            bt['s'][f] = t(s).view(B, N, Km)
            if f in h_fams:
                bt['h'][f] = t(A[f + '_h'][u_src].astype(np.float32))
        if 'p' in fams:
            p_src, p_dst = self._flat(self.p_off[idx], Q, N, max(Qm, 1))
            pd = np.zeros((B * N * Qm, 2), dtype=np.float32)
            pd[p_dst] = A['p_d'][p_src]
            bt.update(p_src=p_src, p_dst=t(p_dst), p_d=t(pd).view(B, N, Qm, 2))
            if 'p' in h_fams:
                bt['h']['p'] = t(A['p_h'][p_src].astype(np.float32))
        return bt

    def dense(self, f):
        """the whole split padded, float64 numpy: unary family -> [n, N, Kg]; 'p' -> the antisymmetrised difference d [n, N, Qg]; 'p_raw' -> [n, N, Qg, 2]"""
        if f not in self._dense:
            bt = self.batch(np.arange(self.n), fams=(('p',) if f in ('p', 'p_raw') else (f,)))
            if f in ('p', 'p_raw'):
                raw = bt['p_d'].double().numpy()
                self._dense['p_raw'], self._dense['p'] = raw, (raw[..., 0] - raw[..., 1]) / 2
            else:
                self._dense[f] = bt['s'][f].double().numpy()
        return self._dense[f]

    def item_agent(self, f):
        """for every cache item of family f (cache order): (row index, agent index)"""
        src, dst = self._flat(self.p_off, self.Q, self.N, max(self.Qg, 1)) if f == 'p' else self._flat(self.u_off, self.K, self.N, self.Kg)
        width = max(self.Qg, 1) if f == 'p' else self.Kg
        row, ag = np.zeros(len(src), dtype=np.int64), np.zeros(len(src), dtype=np.int64)
        row[src], ag[src] = dst // (self.N * width), (dst // width) % self.N
        return row, ag


# ================================================================ exact Gaussian inference and Gaussian belief propagation
def fg_solve(s, w, cmask, kappa, pa=None, pb=None, d=None, u=None, lambda0=LAMBDA0, return_b=False):
    """exact posterior of E(theta, b): the joint (K + N) system, batched and padded (computed in float64, returned in the dtype of s; differentiable).
    s, w [B, F, N, K]: scores and precisions of the F unary families (F may be 0); cmask bool [B, K]: real candidates; kappa: float, 0-d tensor or [B];
    pa, pb int64 [B, Q], d, u [B, N, Q]: pair endpoints (theta_a - theta_b), differences and precisions. Padded candidates are masked here whatever s / w hold
    there; a pair is ignored when it touches a padded candidate or has pa == pb (the padding convention pa = pb = 0).
    Returns (mean [B, K], var [B, K]) = the posterior mean of theta and the diagonal of its covariance (0 and 1 / lambda0 on padded candidates);
    with return_b also the posterior mean of the offsets b [B, N]."""
    dt, f64, dev = s.dtype, torch.float64, s.device
    B, F, N, K = s.shape
    m = cmask[:, None, None, :]
    w = w.to(f64).masked_fill(~m, 0.0)
    ws = w * s.to(f64).masked_fill(~m, 0.0)
    W, WS = w.sum(1), ws.sum(1)                                                # [B, N, K]
    kap = torch.as_tensor(kappa, dtype=f64, device=dev).expand(B)
    dth, eth = lambda0 + W.sum(1), WS.sum(1)                                   # [B, K]: the diagonal and the information vector of the theta block
    off = torch.zeros(B, K * K, dtype=f64, device=dev)
    if u is not None and pa is not None and pa.shape[1] > 0:
        valid = (cmask.gather(1, pa) & cmask.gather(1, pb) & (pa != pb))[:, None, :]
        uu = u.to(f64).masked_fill(~valid, 0.0)
        U, G = uu.sum(1), (uu * d.to(f64).masked_fill(~valid, 0.0)).sum(1)     # [B, Q]
        dth = dth.scatter_add(1, pa, U).scatter_add(1, pb, U)
        eth = eth.scatter_add(1, pa, G).scatter_add(1, pb, -G)
        off = off.scatter_add(1, pa * K + pb, -U).scatter_add(1, pb * K + pa, -U)
    A = torch.cat([torch.cat([off.view(B, K, K) + torch.diag_embed(dth), W.transpose(1, 2)], 2),
                   torch.cat([W, torch.diag_embed(kap[:, None] + W.sum(2))], 2)], 1)                   # [B, K + N, K + N], the order is (theta, b)
    rhs = torch.cat([eth, WS.sum(2)], 1)
    L = torch.linalg.cholesky(A)
    x = torch.cholesky_solve(rhs[:, :, None], L)[:, :, 0]
    cov = torch.cholesky_solve(torch.eye(K + N, dtype=f64, device=dev).expand(B, K + N, K + N), L)
    mean, var = x[:, :K].to(dt), cov.diagonal(dim1=1, dim2=2)[:, :K].to(dt)
    return (mean, var, x[:, K:].to(dt)) if return_b else (mean, var)


GBPResult = namedtuple('GBPResult', 'mean var b_mean iters converged')


@torch.no_grad()
def gbp(s, w, cmask, kappa, pa=None, pb=None, d=None, u=None, lambda0=LAMBDA0, damping=0.0, tol=1e-10, max_iters=2000):
    """scalar Gaussian belief propagation on the factor graph of E(theta, b) (same arguments as fg_solve). Variable nodes theta_c and b_i; the two prior
    factors; one two-variable factor per unary term (theta_c -- b_i) and per pair term (theta_a -- theta_b). Synchronous updates of every factor-to-variable
    message in information form (eta, lambda), each damped as new = damping * old + (1 - damping) * update; a variable-to-factor message is the belief minus
    the message of that factor. Runs until the largest change of a belief mean of a question is below tol (or max_iters).
    Returns GBPResult(mean [B, K], var [B, K] (belief variances: exact on trees, over-confident on loopy graphs), b_mean [B, N],
    iters int64 [B] (iterations until that question converged; max_iters when it did not), converged bool [B])."""
    dt, f64, dev = s.dtype, torch.float64, s.device
    B, F, N, K = s.shape
    m = cmask[:, None, None, :]
    w, s = w.to(f64).masked_fill(~m, 0.0), s.to(f64).masked_fill(~m, 0.0)
    kap = torch.as_tensor(kappa, dtype=f64, device=dev).expand(B)
    has_p = u is not None and pa is not None and pa.shape[1] > 0
    Q = pa.shape[1] if has_p else 0
    if has_p:
        valid = (cmask.gather(1, pa) & cmask.gather(1, pb) & (pa != pb))[:, None, :]
        u, d = u.to(f64).masked_fill(~valid, 0.0), d.to(f64).masked_fill(~valid, 0.0)
    z4, z3 = torch.zeros(B, F, N, K, dtype=f64, device=dev), torch.zeros(B, N, Q, dtype=f64, device=dev)
    ut_e, ut_l, ub_e, ub_l = z4, z4, z4, z4                                    # unary factor (f, i, c) -> theta_c and -> b_i
    qa_e, qa_l, qb_e, qb_l = z3, z3, z3, z3                                    # pair factor (i, q) -> theta_a and -> theta_b
    tiny = 1e-300

    def beliefs():
        th_e, th_l = ut_e.sum((1, 2)), lambda0 + ut_l.sum((1, 2))              # [B, K]
        if has_p:
            th_e = th_e.scatter_add(1, pa, qa_e.sum(1)).scatter_add(1, pb, qb_e.sum(1))
            th_l = th_l.scatter_add(1, pa, qa_l.sum(1)).scatter_add(1, pb, qb_l.sum(1))
        return th_e, th_l, ub_e.sum((1, 3)), kap[:, None] + ub_l.sum((1, 3))  # theta (eta, lambda) [B, K], b (eta, lambda) [B, N]
    th_e, th_l, b_e, b_l = beliefs()
    iters = torch.full((B,), max_iters, dtype=torch.int64, device=dev)
    done = torch.zeros(B, dtype=torch.bool, device=dev)
    for k in range(1, max_iters + 1):
        t_e, t_l = th_e[:, None, None, :] - ut_e, (th_l[:, None, None, :] - ut_l).clamp_min(tiny)       # theta_c -> unary factor
        o_e, o_l = b_e[:, None, :, None] - ub_e, (b_l[:, None, :, None] - ub_l).clamp_min(tiny)          # b_i -> unary factor
        nt_l = w * o_l / (w + o_l)                                                                     # (5): the precisions in series
        nt_e = nt_l * (s - o_e / o_l)
        nb_l = w * t_l / (w + t_l)
        nb_e = nb_l * (s - t_e / t_l)
        if has_p:
            a_e, a_l = th_e.gather(1, pa)[:, None, :] - qa_e, (th_l.gather(1, pa)[:, None, :] - qa_l).clamp_min(tiny)   # theta_a -> pair factor
            c_e, c_l = th_e.gather(1, pb)[:, None, :] - qb_e, (th_l.gather(1, pb)[:, None, :] - qb_l).clamp_min(tiny)   # theta_b -> pair factor
            na_l = u * c_l / (u + c_l)                                                                 # (6)
            na_e = na_l * (c_e / c_l + d)
            nb2_l = u * a_l / (u + a_l)
            nb2_e = nb2_l * (a_e / a_l - d)
            qa_e, qa_l = damping * qa_e + (1 - damping) * na_e, damping * qa_l + (1 - damping) * na_l
            qb_e, qb_l = damping * qb_e + (1 - damping) * nb2_e, damping * qb_l + (1 - damping) * nb2_l
        ut_e, ut_l = damping * ut_e + (1 - damping) * nt_e, damping * ut_l + (1 - damping) * nt_l
        ub_e, ub_l = damping * ub_e + (1 - damping) * nb_e, damping * ub_l + (1 - damping) * nb_l
        old_t, old_b = th_e / th_l, b_e / b_l
        th_e, th_l, b_e, b_l = beliefs()
        delta = torch.maximum((th_e / th_l - old_t).abs().amax(1), (b_e / b_l - old_b).abs().amax(1))
        newly = (delta < tol) & ~done
        iters[newly] = k
        done |= newly
        if bool(done.all()):
            break
    mean = (th_e / th_l).masked_fill(~cmask, 0.0)
    return GBPResult(mean.to(dt), (1.0 / th_l).to(dt), (b_e / b_l).to(dt), iters, done)


# ================================================================ models
def make_head(d, hidden=128, dropout=0.1):
    """LayerNorm(d) -> Linear(d, 128) -> GELU -> Dropout(0.1) -> Linear(128, 1), the last layer zero-initialised (training starts at the homoscedastic model)"""
    head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, 1))
    nn.init.zeros_(head[-1].weight)
    nn.init.zeros_(head[-1].bias)
    return head


def _put(vals, dst, size):
    """scatter the real items into a flat zero tensor (differentiable in vals)"""
    return torch.zeros((size,) + tuple(vals.shape[1:]), dtype=vals.dtype, device=vals.device).index_copy(0, dst, vals)


def _msq(x):
    return (x ** 2).mean() if x.numel() else x.new_zeros(())


class FGHeads(nn.Module):
    """the factor graph with learned precisions. Scalars: g[f] (log-precision of family f, initial 0), log_kappa (initial 0), log_alpha (initial 0).
    het: log-precision = g[f] + MLP_f(hidden state); for a pair the MLP output is averaged over the two presentation orders.
    mean_head: s <- s + MLP'_f(hidden state); for a pair each presentation order is corrected before the antisymmetrisation d = (col0 - col1) / 2."""

    def __init__(self, d, fams, het=False, mean_head=False, hidden=128, dropout=0.1, lambda0=LAMBDA0):
        super().__init__()
        self.fams, self.het, self.mean_head, self.lambda0 = tuple(fams), bool(het), bool(mean_head), float(lambda0)
        self.h_fams = self.fams if (het or mean_head) else ()
        self.g = nn.ParameterDict({f: nn.Parameter(torch.zeros(())) for f in self.fams})
        self.log_kappa, self.log_alpha = nn.Parameter(torch.zeros(())), nn.Parameter(torch.zeros(()))
        self.prec = nn.ModuleDict({f: make_head(d, hidden, dropout) for f in self.fams}) if het else None
        self.corr = nn.ModuleDict({f: make_head(d, hidden, dropout) for f in self.fams}) if mean_head else None

    def factors(self, bt):
        """the factors of a batch: s, w [B, F, N, K]; d, u [B, N, Q] or None; kappa (0-d); reg = sum over heads of the mean squared MLP output;
        logp[f] = the log-precision of every real factor (heteroscedastic only; unary [M], pair [Mp], in the order of bt['u_src'] / bt['p_src'])"""
        B, N, K, Q, cm = bt['B'], bt['N'], bt['K'], bt['Q'], bt['cmask']
        S, W, logp, reg = [], [], {}, torch.zeros((), device=cm.device)
        for f in self.fams:
            if f == 'p':
                continue
            s, h = bt['s'][f], bt['h'].get(f)
            if self.corr is not None:
                dm = self.corr[f](h).squeeze(-1)
                reg = reg + _msq(dm)
                s = s + _put(dm, bt['u_dst'], B * N * K).view(B, N, K)
            if self.het:
                o = self.prec[f](h).squeeze(-1)                                 # [M]
                reg = reg + _msq(o)
                logp[f] = (self.g[f] + o).clamp(-LOG_CLAMP, LOG_CLAMP)
                w = _put(logp[f].exp(), bt['u_dst'], B * N * K).view(B, N, K)
            else:
                w = self.g[f].clamp(-LOG_CLAMP, LOG_CLAMP).exp() * cm[:, None, :].float().expand(B, N, K)
            S.append(s)
            W.append(w)
        d = u = None
        if 'p' in self.fams and Q > 0:
            raw, h = bt['p_d'], bt['h'].get('p')                                # [B, N, Q, 2], [Mp, 2, d]
            if self.corr is not None:
                dm = self.corr['p'](h).squeeze(-1)                              # [Mp, 2]
                reg = reg + _msq(dm)
                raw = raw + _put(dm, bt['p_dst'], B * N * Q).view(B, N, Q, 2)
            d = (raw[..., 0] - raw[..., 1]) / 2
            if self.het:
                o = self.prec['p'](h).squeeze(-1).mean(1)                       # [Mp]: the mean over the two presentation orders
                reg = reg + _msq(o)
                logp['p'] = (self.g['p'] + o).clamp(-LOG_CLAMP, LOG_CLAMP)
                u = _put(logp['p'].exp(), bt['p_dst'], B * N * Q).view(B, N, Q)
            else:
                u = self.g['p'].clamp(-LOG_CLAMP, LOG_CLAMP).exp() * bt['qmask'][:, None, :].float().expand(B, N, Q)
        s = torch.stack(S, 1) if S else torch.zeros(B, 0, N, K, device=cm.device)
        w = torch.stack(W, 1) if W else torch.zeros(B, 0, N, K, device=cm.device)
        return dict(s=s, w=w, d=d, u=u, kappa=self.log_kappa.clamp(-LOG_CLAMP, LOG_CLAMP).exp(), reg=reg, logp=logp)

    def forward(self, bt):
        fa = self.factors(bt)
        mean, var = fg_solve(fa['s'], fa['w'], bt['cmask'], fa['kappa'], bt['pa'], bt['pb'], fa['d'], fa['u'], self.lambda0)
        return dict(score=mean, var=var, logits=self.log_alpha.clamp(-LOG_CLAMP, LOG_CLAMP).exp() * mean, reg=fa['reg'], logp=fa['logp'])

    def scalars(self):
        out = {f'g_{f}': float(self.g[f].detach()) for f in self.fams}
        out.update(log_kappa=float(self.log_kappa.detach()), log_alpha=float(self.log_alpha.detach()))
        return out


class SetComparator(nn.Module):
    """the structure-free control: one token per (agent, candidate) = Linear(LayerNorm(hidden state of family u)) to dim 64 + Linear([score, mean signed
    pairwise difference involving that candidate]); two layers, each = attention across the agents of the same candidate, then across the candidates of the
    same agent (padded candidates masked), then a feed-forward block; mean over agents; a linear score per candidate. No positions: equivariant on both axes."""

    def __init__(self, d, use_p=True, dim=64, heads=4, layers=2, dropout=0.1):
        super().__init__()
        self.fams, self.h_fams, self.dim = (('u', 'p') if use_p else ('u',)), ('u',), dim
        self.norm, self.proj, self.feat, self.drop = nn.LayerNorm(d), nn.Linear(d, dim), nn.Linear(2, dim), nn.Dropout(dropout)
        self.blocks = nn.ModuleList([nn.ModuleDict(dict(
            n1=nn.LayerNorm(dim), a1=nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True),
            n2=nn.LayerNorm(dim), a2=nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True),
            n3=nn.LayerNorm(dim), ff=nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * dim, dim)))) for _ in range(layers)])
        self.out_norm, self.out = nn.LayerNorm(dim), nn.Linear(dim, 1)

    def forward(self, bt):
        B, N, K, Q, cm = bt['B'], bt['N'], bt['K'], bt['Q'], bt['cmask']
        s = bt['s']['u']
        md = torch.zeros_like(s)
        if 'p' in self.fams and Q > 0:
            dq = (bt['p_d'][..., 0] - bt['p_d'][..., 1]) / 2                    # [B, N, Q], 0 on padded pairs
            ia, ib = bt['pa'][:, None, :].expand(B, N, Q), bt['pb'][:, None, :].expand(B, N, Q)
            md = md.scatter_add(2, ia, dq).scatter_add(2, ib, -dq) / (cm.sum(1) - 1).clamp_min(1)[:, None, None]
        x = _put(self.drop(self.proj(self.norm(bt['h']['u']))), bt['u_dst'], B * N * K).view(B, N, K, self.dim) + self.feat(torch.stack([s, md], -1))
        kpm = (~cm)[:, None, :].expand(B, N, K).reshape(B * N, K)
        for blk in self.blocks:
            y = blk['n1'](x).permute(0, 2, 1, 3).reshape(B * K, N, self.dim)    # across the agents of the same candidate
            x = x + self.drop(blk['a1'](y, y, y, need_weights=False)[0]).view(B, K, N, self.dim).permute(0, 2, 1, 3)
            y = blk['n2'](x).reshape(B * N, K, self.dim)                        # across the candidates of the same agent
            x = x + self.drop(blk['a2'](y, y, y, key_padding_mask=kpm, need_weights=False)[0]).view(B, N, K, self.dim)
            x = x + self.drop(blk['ff'](blk['n3'](x)))
        score = self.out(self.out_norm(x.mean(1))).squeeze(-1).masked_fill(~cm, 0.0)
        return dict(score=score, var=None, logits=score, reg=score.new_zeros(()), logp={})

    def scalars(self):
        return {}


def listwise_loss(logits, labels, cmask, use_none=True):
    """cross-entropy of softmax over [logits of the real candidates, + a "none of them" option with logit 0] against the target = uniform over the correct
    candidates, or "none" when no candidate is correct. use_none False: no extra option, rows without a correct candidate do not count.
    Returns (mean over the rows that count, per-row loss [B], keep [B] = 1.0 for the rows that count)."""
    pos = (labels > 0.5) & cmask
    npos = pos.sum(1)
    z = logits.masked_fill(~cmask, -1e30)
    tgt = pos.to(z.dtype) / npos.clamp_min(1)[:, None]
    if use_none:
        z = torch.cat([z, z.new_zeros(z.shape[0], 1)], 1)
        tgt = torch.cat([tgt, (npos == 0).to(z.dtype)[:, None]], 1)
        keep = torch.ones_like(npos, dtype=z.dtype)
    else:
        keep = (npos > 0).to(z.dtype)
    per = -(tgt * Fn.log_softmax(z, 1)).sum(1)
    return (per * keep).sum() / keep.sum().clamp_min(1.0), per, keep


# ================================================================ training and prediction
@torch.no_grad()
def predict(model, sp, idx=None, device='cpu', batch=512, use_none=True):
    """scores [len(idx), sp.Kg] (float64 numpy, -inf on padded candidates), the mean listwise loss, and for heteroscedastic arms logp[f] = the log-precision
    of every factor in cache order (nan for the questions not in idx)"""
    model.eval()
    idx = np.arange(sp.n) if idx is None else np.asarray(idx, dtype=np.int64)
    score, tot, cnt, logp = np.full((len(idx), sp.Kg), -np.inf), 0.0, 0.0, {}
    for j in range(0, len(idx), batch):
        bt = sp.batch(idx[j:j + batch], model.fams, model.h_fams, device)
        out = model(bt)
        _, per, keep = listwise_loss(out['logits'], bt['labels'], bt['cmask'], use_none)
        tot, cnt = tot + float((per * keep).sum()), cnt + float(keep.sum())
        sc = out['score'].double().masked_fill(~bt['cmask'], -np.inf).cpu().numpy()
        score[j:j + sc.shape[0], :sc.shape[1]] = sc
        for f, v in out['logp'].items():
            a = logp.setdefault(f, np.full(len(sp.cache.arrays['p_d' if f == 'p' else 'u_s']), np.nan))
            a[bt['p_src' if f == 'p' else 'u_src']] = v.double().cpu().numpy()
    return dict(score=score, loss=tot / max(cnt, 1.0), logp=logp)


def holdout_split(n, seed, frac=0.15):
    """(train indices, held-out indices): a seeded permutation, the first round(frac * n) (at least 1) questions are held out for early stopping"""
    perm = np.random.RandomState(seed).permutation(n)
    k = min(max(1, int(round(frac * n))), n - 1) if n > 1 else 0
    return np.sort(perm[k:]), np.sort(perm[:k])


def build_model(arm, d, avail, mean_head=False):
    """the model of a trained arm, or (None, reason) when the cache lacks a family"""
    if arm == 'SET':
        return SetComparator(d, use_p='p' in avail), None
    fams, het = ARM_DEF[arm]
    miss = [f for f in fams if f not in avail]
    if miss:
        return None, f'families {miss} are not in the cache'
    return FGHeads(d, fams, het=het, mean_head=mean_head and het), None


def train_arm(model, sp, tr_idx, ho_idx, cfg=None, device='cpu', log=None, name='arm'):
    """AdamW (lr for matrices / biases / norms, lr_scalar for the 0-d scalars; weight decay on the weight matrices only), batches of questions, up to
    cfg['epochs'] epochs, early stopping with cfg['patience'] on the held-out listwise loss (evaluated without dropout, without the regulariser); the best
    state (the initial one included) is restored. cfg keys: DEFAULTS + seed + use_none. Returns the training record."""
    c = dict(DEFAULTS, seed=0, use_none=True)
    c.update(cfg or {})
    log = log or (lambda m: None)
    t0 = time.time()
    model.to(device)
    ps = list(model.parameters())
    groups = [dict(params=[p for p in ps if p.ndim == 0], lr=c['lr_scalar'], weight_decay=0.0), dict(params=[p for p in ps if p.ndim >= 2], lr=c['lr'], weight_decay=c['wd']),
              dict(params=[p for p in ps if p.ndim == 1], lr=c['lr'], weight_decay=0.0)]
    opt = torch.optim.AdamW([g for g in groups if g['params']])
    rng = np.random.RandomState(c['seed'])

    def held():
        ev = predict(model, sp, ho_idx, device, use_none=c['use_none'])
        return ev['loss'], float(100 * sp.pos[ho_idx, pick_first(ev['score'])].mean())
    ho_loss, ho_em = held()
    best = dict(loss=ho_loss, epoch=0, state={k: v.detach().clone() for k, v in model.state_dict().items()})
    curve, stop = [[0, None, rnd(ho_loss), rnd(ho_em, 2)]], 'epochs'
    for ep in range(1, c['epochs'] + 1):
        model.train()
        perm, tot, nb = rng.permutation(tr_idx), 0.0, 0
        for j in range(0, len(perm), c['batch']):
            bt = sp.batch(perm[j:j + c['batch']], model.fams, model.h_fams, device)
            out = model(bt)
            loss = listwise_loss(out['logits'], bt['labels'], bt['cmask'], c['use_none'])[0]
            total = loss + c['beta'] * out['reg']
            if not bool(torch.isfinite(total.detach())):
                stop = 'non-finite loss'
                break
            opt.zero_grad()
            total.backward()
            opt.step()
            tot, nb = tot + float(loss.detach()), nb + 1
        if stop != 'epochs':
            break
        ho_loss, ho_em = held()
        curve.append([ep, rnd(tot / max(nb, 1)), rnd(ho_loss), rnd(ho_em, 2)])
        if ho_loss < best['loss'] - 1e-6:
            best = dict(loss=ho_loss, epoch=ep, state={k: v.detach().clone() for k, v in model.state_dict().items()})
        log(f'{name}: epoch {ep} train {tot / max(nb, 1):.4f} held-out {ho_loss:.4f} em {ho_em:.2f} (best epoch {best["epoch"]} {best["loss"]:.4f})')
        if ep - best['epoch'] >= c['patience']:
            stop = 'patience'
            break
    model.load_state_dict(best['state'])
    model.eval()
    return dict(epochs_run=len(curve) - 1, best_epoch=best['epoch'], best_holdout_loss=rnd(best['loss']), stop=stop, curve=curve, scalars={k: rnd(v) for k, v in model.scalars().items()},
                n_params=int(sum(p.numel() for p in ps)), n_train=int(len(tr_idx)), n_holdout=int(len(ho_idx)), seconds=round(time.time() - t0, 2))


# ================================================================ readouts (numpy)
def auroc(scores, labels):
    """area under the ROC curve = P(score of a positive > score of a negative) + 1/2 P(equal); None without both classes"""
    s, y = np.asarray(scores, dtype=np.float64).ravel(), np.asarray(labels).ravel() > 0.5
    n1, n0 = float(y.sum()), float((~y).sum())
    if n1 == 0 or n0 == 0:
        return None
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(cnt) - (cnt - 1) / 2.0)[inv.ravel()]                    # average ranks, 1-based
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def boot_diff(a, b, n_boot=2000, seed=BOOT_SEED):
    """paired bootstrap over questions of mean(a) - mean(b), in points: [difference, 2.5 %, 97.5 %]"""
    dlt = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = len(dlt)
    if n == 0:
        return None
    rng = np.random.RandomState(seed)
    bs = np.concatenate([dlt[rng.randint(0, n, (min(200, n_boot - k), n))].mean(1) for k in range(0, n_boot, 200)])
    return [round(float(100 * dlt.mean()), 3), round(float(100 * np.percentile(bs, 2.5)), 3), round(float(100 * np.percentile(bs, 97.5)), 3)]


def pick_first(score):
    """argmax over the real candidates (padded ones hold -inf), the first maximum on ties"""
    return np.argmax(score, 1)


def masked(score, cm):
    return np.where(cm, score, -np.inf)


def sel_metrics(pick, sp):
    """exact match (percent), conditional selection (chosen correct | the union holds a correct candidate), ok [n] (0 / 1 per question)"""
    ok = sp.pos[np.arange(sp.n), pick].astype(np.float64)
    has = sp.pos.any(1)
    return dict(n=int(sp.n), em=rnd(100 * ok.mean(), 3), cond_sel=rnd(ok[has].mean()) if has.any() else None), ok


def pair_accuracy(score, sp):
    """within-question pairwise accuracy of a score on the questions holding both a correct and a wrong candidate: over all (correct a, wrong b) pairs,
    1 when score_a > score_b, 1/2 on a tie"""
    P = sp.pos[:, :, None] & (~sp.pos & sp.cm)[:, None, :]
    if not P.any():
        return dict(pair_acc=None, n_pairs=0, n_decidable=0)
    sc = np.where(sp.cm, score, 0.0)
    df = (sc[:, :, None] - sc[:, None, :])[P]
    return dict(pair_acc=rnd(np.mean(np.where(df > 0, 1.0, np.where(df == 0, 0.5, 0.0)))), n_pairs=int(P.sum()), n_decidable=int(P.any((1, 2)).sum()))


def copeland_pick(D, sp, tie):
    """Copeland majority on signs: pair q = (a, b) goes to a when most agents have D_iq > 0 (1/2 each on a tied vote); the candidate with most pair wins,
    ties broken by the score `tie` [n, Kg] (the plain sum)"""
    V = np.sign(D).sum(1)                                                      # [n, Qg]
    wa = np.where(V > 0, 1.0, np.where(V == 0, 0.5, 0.0)) * sp.qm
    cop, r = np.zeros((sp.n, sp.Kg)), np.repeat(np.arange(sp.n)[:, None], sp.Qg, 1)
    np.add.at(cop, (r, sp.pa), wa)
    np.add.at(cop, (r, sp.pb), (1.0 - wa) * sp.qm)
    cop = masked(cop, sp.cm)
    return pick_first(np.where(cop == cop.max(1, keepdims=True), masked(tie, sp.cm), -np.inf))


def n_eff(Dm, R=None):
    """(rho, N / (1 + (N - 1) rho)): rho = the mean off-diagonal correlation of the columns of Dm [rows, N]; with roles R [rows, N] every row is first
    sorted informed-first (agents are exchangeable by index; the convention of l9_stage0.pair_stats)"""
    N = Dm.shape[1] if Dm.ndim == 2 else 0
    if N < 2 or Dm.shape[0] < 3:
        return None, None
    if R is not None:
        Dm = np.take_along_axis(Dm, np.argsort(-R.astype(np.int64), 1, kind='stable'), 1)
    with np.errstate(all='ignore'):
        off = np.corrcoef(Dm.T)[~np.eye(N, dtype=bool)]
    if not np.isfinite(off).any():
        return None, None
    rho = float(np.nanmean(off))
    return rnd(rho), rnd(N / (1 + (N - 1) * rho))


def _by_role(x, R):
    return dict(all=rnd(x.mean()) if x.size else None, informed=rnd(x[R].mean()) if R.any() else None, uninformed=rnd(x[~R].mean()) if (~R).any() else None)


def controls(sp, n_boot=2000, seed=BOOT_SEED):
    """the training-free controls and the model-independent diagnostics of a split. Returns (record, picks of the selection controls, ok of SUM)."""
    S, n, N = sp.dense('u'), sp.n, sp.N
    tot = S.sum(1)
    base_m, base = sel_metrics(pick_first(masked(tot, sp.cm)), sp)
    out, picks = dict(n=n, mean_K=rnd(sp.K.mean(), 3), pool_ceiling=rnd(100 * sp.pos.any(1).mean(), 3), sum=dict(base_m, **pair_accuracy(tot, sp))), {}

    def add(name, pick):
        m, ok = sel_metrics(pick, sp)
        out[name], picks[name] = dict(m, diff_vs_sum=boot_diff(ok, base, n_boot, seed)), pick
    inf_sum = (S * sp.inf[:, :, None]).sum(1)
    add('oracle_informed', pick_first(masked(np.where(sp.inf.any(1)[:, None], inf_sum, tot), sp.cm)))          # no informed agent: the plain sum
    single = [sel_metrics(pick_first(masked(S[:, i], sp.cm)), sp)[0]['em'] for i in range(N)]
    out['best_single'] = dict(em_agents=single, em_mean=rnd(np.mean(single), 3), em_max=rnd(np.max(single), 3))
    out['own_answer_em_mean'] = rnd(100 * sp.pos[np.arange(n)[:, None], sp.tops].mean(), 3)
    r, a, b = np.nonzero(sp.pos[:, :, None] & (~sp.pos & sp.cm)[:, None, :])    # the decidable (correct a, wrong b) pairs
    Du = S[r, :, a] - S[r, :, b]                                                # [pairs, N] the agents' unary score differences, positive = right
    R = sp.inf[r]
    rho, ne = n_eff(Du, R)
    out['unary'] = dict(n_pairs=int(len(r)), pair_acc_agent=_by_role(np.where(Du > 0, 1.0, np.where(Du == 0, 0.5, 0.0)), R), rho=rho, n_eff=ne, n_eff_by_index=n_eff(Du)[1])
    if sp.Qg > 0:
        add('copeland_u', copeland_pick(np.take_along_axis(S, sp.pa[:, None, :], 2) - np.take_along_axis(S, sp.pb[:, None, :], 2), sp, tot))
    if 'p' in sp.fams and sp.Qg > 0:
        D, raw = sp.dense('p'), sp.dense('p_raw')
        add('copeland', copeland_pick(D, sp, tot))
        t = torch.from_numpy
        bt_mean, _ = fg_solve(torch.zeros(n, 0, N, sp.Kg, dtype=torch.float64), torch.zeros(n, 0, N, sp.Kg, dtype=torch.float64), t(sp.cm), 1.0, t(sp.pa), t(sp.pb), t(D),
                              t(np.repeat(sp.qm[:, None, :], N, 1).astype(np.float64)))
        add('bradley_terry', pick_first(masked(bt_mean.numpy(), sp.cm)))
        out['bradley_terry'].update(pair_accuracy(bt_mean.numpy(), sp))
        qi = np.full((n, sp.Kg, sp.Kg), -1, dtype=np.int64)                     # (row, a, b) -> pair index and orientation
        sg = np.zeros((n, sp.Kg, sp.Kg))
        rr, qq = np.nonzero(sp.qm)
        qi[rr, sp.pa[rr, qq], sp.pb[rr, qq]], qi[rr, sp.pb[rr, qq], sp.pa[rr, qq]] = qq, qq
        sg[rr, sp.pa[rr, qq], sp.pb[rr, qq]], sg[rr, sp.pb[rr, qq], sp.pa[rr, qq]] = 1.0, -1.0
        Dc = D[r, :, qi[r, a, b]] * sg[r, a, b][:, None]                        # [pairs, N] the comparator differences, positive = right
        rho, ne = n_eff(Dc, R)
        Rq = np.repeat(sp.inf[:, :, None], sp.Qg, 2)[np.repeat(sp.qm[:, None, :], N, 1)]
        inc = (raw[..., 0] * raw[..., 1] > 0)[np.repeat(sp.qm[:, None, :], N, 1)]
        with np.errstate(all='ignore'):
            cu = rnd(np.corrcoef(Dc.ravel(), Du.ravel())[0, 1]) if len(r) > 2 else None                # is the comparator a different measurement from the unary difference
        out['comparator'] = dict(n_pairs=int(len(r)), pair_acc_agent=_by_role(np.where(Dc > 0, 1.0, np.where(Dc == 0, 0.5, 0.0)), R), rho=rho, n_eff=ne, n_eff_by_index=n_eff(Dc)[1],
                                 order_inconsistent=_by_role(inc.astype(np.float64), Rq), n_items=int(inc.size), corr_with_unary=cu)
    else:
        out['copeland'] = out['bradley_terry'] = out['comparator'] = None      # family p is not in the cache
    return out, picks, base


def precision_diag(logp, sp):
    """heteroscedastic arms: per family the mean log-precision of the factors of informed / uninformed agents and its AUROC as a predictor of "this agent is
    informed"; for unary families also the median effective number of contributing agents per candidate (sum w)^2 / sum w^2"""
    out = {}
    for f, lw in logp.items():
        row, ag = sp.item_agent(f)
        role, ok = sp.inf[row, ag], np.isfinite(lw)
        a, b, au = lw[ok & role], lw[ok & ~role], auroc(lw[ok], role[ok])
        out[f] = dict(n=int(ok.sum()), mean_logprec_informed=rnd(a.mean()) if a.size else None, mean_logprec_uninformed=rnd(b.mean()) if b.size else None,
                      sd_logprec=rnd(lw[ok].std()) if ok.any() else None, auroc_informed=None if au is None else rnd(au))
        if f != 'p' and ok.all():
            src, dst = sp._flat(sp.u_off, sp.K, sp.N, sp.Kg)
            W = np.zeros(sp.n * sp.N * sp.Kg)
            W[dst] = np.exp(lw[src])
            W = W.reshape(sp.n, sp.N, sp.Kg)
            out[f]['n_contrib_median'] = rnd(np.median((W.sum(1) ** 2 / np.maximum((W ** 2).sum(1), 1e-300))[sp.cm]))
    return out


@torch.no_grad()
def gbp_check(model, sp, device='cpu', n=200, max_iters=5000):
    """the largest deviation between gbp and the exact solve on the first n questions of a split, with the precisions of the trained model"""
    model.eval()
    bt = sp.batch(np.arange(min(n, sp.n)), model.fams, model.h_fams, device)
    fa = model.factors(bt)
    args = (fa['s'].double(), fa['w'].double(), bt['cmask'], fa['kappa'].double(), bt['pa'], bt['pb'], None if fa['d'] is None else fa['d'].double(), None if fa['u'] is None else fa['u'].double())
    mean, _, bm = fg_solve(*args, lambda0=model.lambda0, return_b=True)
    res = gbp(*args, lambda0=model.lambda0, max_iters=max_iters)
    dev = torch.maximum((res.mean - mean).abs().masked_fill(~bt['cmask'], 0.0).amax(1), (res.b_mean - bm).abs().amax(1))
    return dict(n=int(bt['B']), max_abs_dev=float(dev.max()), max_abs_dev_converged=float(dev[res.converged].max()) if bool(res.converged.any()) else None,
                iters_mean=rnd(float(res.iters.double().mean()), 2), iters_max=int(res.iters.max()), converged=rnd(float(res.converged.double().mean())), max_iters=max_iters)


# ================================================================ synthetic data (tests and smoke runs only)
def synth_split(n, n_agents=4, d=32, seed=0, families=FAMILIES, signal=1.5, noise_inf=1.0, noise_un=3.0, rho_un=0.9, p_has=0.7, n_informed=2,
                k_probs=(0.3, 0.3, 0.2, 0.1, 0.05, 0.05)):
    """a synthetic split: informed agents score candidate c as signal * (+1 correct / -1 wrong) + noise_inf * noise; the uninformed agents score pure noise
    of sd noise_un with correlation rho_un among them; the hidden state of a factor is +/- a fixed direction (the same for every seed) + unit noise, + for an
    informed agent; pair differences likewise (signal * (y_a - y_b), a position bias that the antisymmetrisation removes).
    Returns (meta, rows, arrays) for write_cache."""
    rng, N = np.random.RandomState(seed), n_agents
    enc = np.random.RandomState(777 + d).randn(3, d)                           # the directions that encode "informed" for u, u2, p
    kp = np.asarray(k_probs, dtype=np.float64) / np.sum(k_probs)
    rows, A = [], {k: [] for k in DTYPES}
    for j in range(n):
        K = 1 + int(rng.choice(len(kp), p=kp))
        lab = np.zeros(K)
        if rng.rand() < p_has:
            lab[rng.randint(K)] = 1.0
        inf = sorted(int(i) for i in rng.choice(N, min(n_informed, N), replace=False))
        role = np.zeros(N, dtype=bool)
        role[inf] = True
        y, sgn = 2 * lab - 1, np.where(role, 1.0, -1.0)
        S = None
        for k, f in enumerate(('u', 'u2')):
            shared = rng.randn(K)
            Sf = np.where(role[:, None], signal * y[None, :] + noise_inf * rng.randn(N, K), noise_un * (np.sqrt(rho_un) * shared[None, :] + np.sqrt(1 - rho_un) * rng.randn(N, K)))
            Sf = Sf + 0.5 * rng.randn(N, 1)                                     # a per-agent offset (what b_i absorbs)
            H = sgn[:, None, None] * enc[k][None, None, :] + rng.randn(N, K, d)
            S = Sf if S is None else S
            if f in families:
                A[f + '_s'].append(Sf.reshape(-1))
                A[f + '_h'].append(H.reshape(N * K, d).astype(np.float32))
        A['u0_s'].append(0.3 * rng.randn(K))
        pq = np.asarray(all_pairs(K), dtype=np.int64).reshape(-1, 2)
        Q = len(pq)
        shared = rng.randn(Q)
        dd = np.where(role[:, None], signal * (y[pq[:, 0]] - y[pq[:, 1]])[None, :] + noise_inf * rng.randn(N, Q), noise_un * (np.sqrt(rho_un) * shared[None, :] + np.sqrt(1 - rho_un) * rng.randn(N, Q)))
        pd = np.stack([dd + 0.7 + 0.2 * rng.randn(N, Q), -dd + 0.7 + 0.2 * rng.randn(N, Q)], -1)
        Hp = sgn[:, None, None, None] * enc[2][None, None, None, :] + rng.randn(N, Q, 2, d)
        if 'p' in families:
            A['p_d'].append(pd.reshape(N * Q, 2))
            A['p_h'].append(Hp.reshape(N * Q, 2, d).astype(np.float32))
        tops = [int(np.argmax(S[i])) if role[i] else int(rng.randint(K)) for i in range(N)]
        rows.append(dict(id=f's{seed}-{j}', gold=f'gold {j}', owner=(f'agent{inf[0]}' if lab.any() else 'none'), informed=inf,
                         union=[f'gold {j}' if lab[c] else f'wrong {j} {c}' for c in range(K)], labels=[float(x) for x in lab], tops=tops))
    layout_rows(rows, N)
    fams = [f for f in FAMILIES if f in families]
    keys = ['u_s', 'u_h', 'u0_s'] + (['u2_s', 'u2_h'] if 'u2' in fams else []) + (['p_d', 'p_h'] if 'p' in fams else [])
    arrays = {k: np.concatenate(A[k], 0) for k in keys}
    return dict(n_agents=N, seed=int(seed), d=int(d), families=fams, synthetic=True), rows, arrays


# ================================================================ CLI
def build_parser():
    ap = argparse.ArgumentParser(description='L9 (D8-99): factor-graph heads on a cache of verifier / comparator scores and hidden states')
    ap.add_argument('--ext', required=True, help='the cache directory (index_<split>.json + feats_<split>.npz)')
    ap.add_argument('--train-split', default='heads')
    ap.add_argument('--eval-splits', default='val,fresh')
    ap.add_argument('--out', required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--arms', default=','.join(ARMS))
    ap.add_argument('--epochs', type=int, default=DEFAULTS['epochs'])
    ap.add_argument('--no-none', action='store_true', help='drop the "none of them" option of the loss (rows without a correct candidate are then skipped)')
    ap.add_argument('--mean-head', action='store_true', help='add the mean-correction head of every family to the heteroscedastic arms')
    ap.add_argument('--device', choices=('cpu', 'cuda'), default=None, help='default: cuda when available')
    for k in ('batch', 'patience', 'n_boot', 'gbp_n'):
        ap.add_argument('--' + k.replace('_', '-'), type=int, default=DEFAULTS[k])
    for k in ('lr', 'lr_scalar', 'wd', 'beta', 'holdout'):
        ap.add_argument('--' + k.replace('_', '-'), type=float, default=DEFAULTS[k])
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    t_start = time.time()
    rp, pp = os.path.join(args.out, 'results.json'), os.path.join(args.out, 'picks.json')
    if os.path.exists(rp):
        raise SystemExit(f'{rp} exists (never overwrite)')
    canon = {a.lower(): a for a in ARMS}
    arms = [a.strip() for a in args.arms.split(',') if a.strip()]
    bad = [a for a in arms if a.lower() not in canon]
    if bad:
        raise SystemExit(f'unknown arms {bad}; known: {", ".join(ARMS)}')
    arms = [canon[a.lower()] for a in arms]
    eval_names = [s.strip() for s in args.eval_splits.split(',') if s.strip()]
    if not eval_names or args.train_split in eval_names:
        raise SystemExit('--eval-splits must name at least one split and must not hold the training split')
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise SystemExit('--device cuda but cuda is not available')
    device = torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    os.makedirs(args.out, exist_ok=True)
    log = Log(os.path.join(args.out, 'log.txt'))
    log(f'l9_heads start pid {os.getpid()} host {platform.node()} ext {args.ext} train {args.train_split} eval {eval_names} seed {args.seed} device {device} out {args.out}')
    tr = Split(load_cache(args.ext, args.train_split))
    ev = {s: Split(load_cache(args.ext, s)) for s in eval_names}
    for s, sp in ev.items():
        if (sp.N, sp.d) != (tr.N, tr.d):
            raise SystemExit(f'split {s}: n_agents {sp.N} d {sp.d}, the training split has {tr.N} / {tr.d}')
    avail = [f for f in FAMILIES if f in tr.fams and all(f in sp.fams for sp in ev.values())]
    tr_idx, ho_idx = holdout_split(tr.n, args.seed, args.holdout)
    log(f'cache: N {tr.N} d {tr.d} families {avail}; {args.train_split} {tr.n} (train {len(tr_idx)} held-out {len(ho_idx)}) ' + ' '.join(f'{s} {sp.n}' for s, sp in ev.items()))
    cfg = dict(epochs=args.epochs, batch=args.batch, lr=args.lr, lr_scalar=args.lr_scalar, wd=args.wd, patience=args.patience, beta=args.beta, seed=args.seed, use_none=not args.no_none)
    res_ctl, ctl_picks, base = {}, {}, {}
    for s, sp in ev.items():
        res_ctl[s], ctl_picks[s], base[s] = controls(sp, args.n_boot)
        c = res_ctl[s]
        log(f'controls {s}: SUM {c["sum"]["em"]} ceiling {c["pool_ceiling"]} oracle-informed {c["oracle_informed"]["em"]} best-single mean {c["best_single"]["em_mean"]} max {c["best_single"]["em_max"]} '
            f'copeland {c["copeland"] and c["copeland"]["em"]} BT {c["bradley_terry"] and c["bradley_terry"]["em"]} n_eff {c["unary"]["n_eff"]}')
    base_all = np.concatenate([base[s] for s in ev])
    res_arms, skipped, models = {}, {}, {}
    picks = {s: dict(ids=sp.ids, arms={}, ok={}, controls={k: v.tolist() for k, v in ctl_picks[s].items()}) for s, sp in ev.items()}

    def readout(arm, scores, rec):
        oks = []
        for s, sp in ev.items():
            pick = pick_first(scores[s])
            m, ok = sel_metrics(pick, sp)
            rec['splits'][s] = dict(m, **pair_accuracy(scores[s], sp), diff_vs_sum=boot_diff(ok, base[s], args.n_boot), n_changed_vs_sum=int((ok != base[s]).sum()))
            picks[s]['arms'][arm], picks[s]['ok'][arm] = pick.tolist(), ok.astype(int).tolist()
            oks.append(ok)
        allok = np.concatenate(oks)
        rec['pooled'] = dict(n=int(len(allok)), em=rnd(100 * allok.mean(), 3), diff_vs_sum=boot_diff(allok, base_all, args.n_boot))
        log(f'{arm}: ' + ' | '.join(f'{s} em {rec["splits"][s]["em"]} cond {rec["splits"][s]["cond_sel"]} pair {rec["splits"][s]["pair_acc"]} diff {rec["splits"][s]["diff_vs_sum"]}' for s in ev)
            + f' | pooled {rec["pooled"]["em"]} diff {rec["pooled"]["diff_vs_sum"]}')
        res_arms[arm] = rec
    for arm in arms:
        if arm == 'SUM':
            readout(arm, {s: masked(sp.dense('u').sum(1), sp.cm) for s, sp in ev.items()}, dict(families=['u'], het=False, train=None, splits={}))
            continue
        torch.manual_seed(args.seed)
        model, why = build_model(arm, tr.d, avail, args.mean_head)
        if model is None:
            skipped[arm] = why
            log(f'{arm}: skipped ({why})')
            continue
        rec = dict(families=list(model.fams), het=bool(getattr(model, 'het', False)), mean_head=bool(getattr(model, 'mean_head', False)), splits={})
        rec['train'] = train_arm(model, tr, tr_idx, ho_idx, cfg, device, log, arm)
        log(f'{arm}: trained {rec["train"]["epochs_run"]} epochs (best {rec["train"]["best_epoch"]}, stop: {rec["train"]["stop"]}) scalars {rec["train"]["scalars"]} {rec["train"]["seconds"]} s')
        preds = {s: predict(model, sp, None, device, use_none=cfg['use_none']) for s, sp in ev.items()}
        readout(arm, {s: preds[s]['score'] for s in ev}, rec)
        for s in ev:
            rec['splits'][s]['loss'] = rnd(preds[s]['loss'])
        if rec['het']:
            rec['diagnostics'] = {s: precision_diag(preds[s]['logp'], sp) for s, sp in ev.items()}
            log(f'{arm}: precision by role ' + ' | '.join(f'{s} {f} inf {v["mean_logprec_informed"]} un {v["mean_logprec_uninformed"]} auroc {v["auroc_informed"]}' for s in ev for f, v in rec['diagnostics'][s].items()))
        models[arm] = model
    gname = next((a for a in ('FG-UP-het', 'FG-U-het') if a in models), None)
    gchk = None
    if gname:
        gchk = dict(arm=gname, splits={s: gbp_check(models[gname], sp, device, args.gbp_n) for s, sp in ev.items()})
        log(f'gbp vs exact ({gname}): ' + ' | '.join(f'{s} max dev {v["max_abs_dev"]:.2e} iters mean {v["iters_mean"]} max {v["iters_max"]} converged {v["converged"]}' for s, v in gchk['splits'].items()))
    with open(os.path.abspath(__file__), 'rb') as fh:
        sha = hashlib.sha256(fh.read()).hexdigest()
    config = dict(vars(args), arms_run=arms, eval_splits_list=eval_names, device=str(device), torch=torch.__version__, numpy=np.__version__, host=platform.node(), n_agents=tr.N, d=tr.d,
                  families=avail, sizes=dict({args.train_split: tr.n}, **{s: sp.n for s, sp in ev.items()}), n_train=int(len(tr_idx)), n_holdout=int(len(ho_idx)), lambda0=LAMBDA0, boot_seed=BOOT_SEED,
                  cache_seed={args.train_split: tr.cache.seed, **{s: sp.cache.seed for s, sp in ev.items()}}, script_sha256=sha)
    jdump(dict(seed=args.seed, splits=picks), pp)
    jdump(dict(batch_name=BATCH, prereg=PREREG, script='l9_heads.py', seed=args.seed, complete=True, config=config, arms=res_arms, skipped=skipped, controls=res_ctl, gbp_check=gchk,
               utc_end=utc(), total_s=round(time.time() - t_start, 1), pid=os.getpid()), rp)
    log(f'l9_heads done: {len(res_arms)} arms, {len(skipped)} skipped ({", ".join(skipped) or "none"}); total {time.time() - t_start:.0f} s')
    return 0


if __name__ == '__main__':
    sys.exit(main())
