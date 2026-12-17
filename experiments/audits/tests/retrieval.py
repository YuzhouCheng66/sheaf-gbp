"""Independent, read-only verification of each published retrieval replay.

Run as python3 -Bu tests/retrieval.py from the release root, with results/
populated. Only NumPy and the Python standard library are required. No text,
model, primary decoder or private data are loaded. The data boundary is the
cached scores/lengths, relevance, tie breaks, ideal gains and lexical scores.
"""
import os
for env in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
            'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[env] = '1'
from collections import Counter
from pathlib import Path
import csv
import hashlib
import itertools
import json
import math
import re
import numpy as np

if not __debug__:
    raise RuntimeError('Run with assertions enabled')

ROOT = Path('results')
TASKS = {'hot': (512, 10), 'scifact': (300, 25), 'nfcorpus': (323, 25)}
WORLDS = ('clean', 'spike', 'cycle', 'split', 'random')
NAMES = ('absolute', 'anchor', 'audit', 'direct', 'gbp', 'huber', 'matched',
         'static', 'top', 'trim')
HEADER = ('id world policy quality base raw lexical exact keep winner faults '
          'calls slots words tokens rounds').split()
GAIN = tuple(1/math.log2(i+2) for i in range(10))
STATS = Counter()
FLIP = Counter()


def read_data(ds, model):
    def read(name, expected):
        with np.load(ROOT / (name + '.npz'), allow_pickle=False) as f:
            assert set(expected) <= set(f.files)
            return {k: f[k] for k in expected}

    n, k = TASKS[ds]
    d = read(ds + '-keys', ['lex', 'tie', 'uid', 'relevance'] +
             (['ideal'] if k == 25 else []))
    d.update(read(ds + '-' + model, ['scores', 'lengths', 'code']))
    assert d['uid'].shape == (n,)
    assert all(re.fullmatch('[0-9a-f]{64}', str(x)) for x in d['uid'])
    if k == 25:
        assert len(set(d['uid'])) == n
    for name, x in d.items():
        if name == 'uid':
            continue
        assert x.shape == (n, 10 if name == 'ideal' else k), name
        assert np.all(np.isfinite(x)), name
    assert np.array_equal(d['code'], np.rint(128*d['scores']))
    assert np.max(abs(d['code'].astype(float))) < 8192
    assert np.all(d['lengths'] > 0)
    assert np.array_equal(d['lengths'], d['lengths'].astype(np.int64))
    assert all(len(set(r)) == k for r in d['tie'])
    rel = d['relevance']
    assert np.all(rel >= 0)
    if k == 10:
        assert np.isin(rel, [0, 1]).all() and np.all(rel.sum(1) == 2)
        assert (d['tie'] == np.arange(k)).all()
    else:
        assert np.all(np.diff(d['ideal'], axis=1) <= 0)
        assert np.all(d['ideal'] >= np.sort(rel, axis=1)[:, ::-1][:, :10])
    return d


def order(z):
    # Preserve the stored floating-point type of the unquantized baseline.
    y = np.round(z, decimals=7).tolist()
    return tuple(sorted(range(len(z)), key=lambda j: -y[j]))


def head(p):
    return frozenset(p[:2]) if len(p) == 10 else p[:10]


class Metrics:
    def __init__(self, d, i, x):
        self.x = x
        self.p = order(x)
        self.rel = d['relevance'][i].tolist()
        self.ideal = self.dcg(d['ideal'][i]) if len(x) == 25 else None
        self.base = self.quality(self.p)
        self.raw = self.quality(order(d['scores'][i]))
        self.lex = self.quality(sorted(range(len(x)), key=lambda j:
                                       (-float(d['lex'][i,j]), int(d['tie'][i,j]))))
        assert all(0 <= v <= 1+1e-12 for v in (self.base, self.raw, self.lex))

    @staticmethod
    def dcg(values):
        return math.fsum(float(v)*w for v, w in zip(values, GAIN))

    def quality(self, p):
        if self.ideal is None:
            return float(all(self.rel[j] == 1 for j in p[:2]))
        return self.dcg(self.rel[j] for j in p[:10])/self.ideal if self.ideal else 0.

    def __call__(self, z):
        p = order(z)
        return (self.quality(p),
                int(np.ptp(z-self.x) < 1e-6), int(head(p) == head(self.p)),
                int(p[0] == self.p[0]))


def groups(k, t, static=False):
    if k == 10:
        edges = list(itertools.combinations(range(5), 2))
        return np.array([[j for j, e in enumerate(edges) if u in e] for u in range(5)])
    # Build parallel classes by sorting item IDs into intercept buckets.
    a, b = np.divmod(np.arange(25), 5)
    labels = [a] + [(b-j*a) % 5 for j in range(2*t if static else t)]
    return np.stack([np.flatnonzero(z == i) for z in labels for i in range(5)])


def faulted(x, requests, i, w, t, absolute=False):
    """Replay the declared first-wave adversary on pre-normalization scores."""
    req = np.asarray(requests) if len(set(map(len, requests))) == 1 else requests
    y = [x[s].copy() for s in req]
    rng = np.random.default_rng(i+548123)
    targets = list(rng.permutation(len(req)))
    if w == 'clean':
        targets = []
    elif w in ('split', 'spike'):
        u = int(x.argmin())
        targets = [j for j in targets if u in req[j]]
    hit = targets[:t]
    for j in hit:
        if w in ('spike', 'split'):
            y[j][req[j] == u] = 6144 if w == 'spike' else x.max()+1024
        elif w == 'cycle':
            y[j] = np.concatenate((y[j][-1:], y[j][:-1]))
        else:
            assert w == 'random'
            y[j] += rng.integers(-1024, 1025, size=len(y[j]))
    # A charged hit need not change a packet, e.g. a constant vector cycled.
    effective = sum(bool(np.any(y[j] != x[req[j]]) if absolute else
                         np.ptp(y[j]-x[req[j]])) for j in hit)
    assert 0 <= effective <= len(hit) <= t
    return y, (len(hit), effective)


def charge(lengths, requests, hit, extra=(), waves=1, absolute=False):
    slots = sum(map(len, requests)) + sum(map(len, extra))
    calls = len(requests)+len(extra)
    words = slots if absolute else slots-calls
    tokens = sum(int(lengths[s].sum()) for s in itertools.chain(requests, extra))
    return hit[0], calls, slots, words, tokens, waves


def path_list(S, y, drops, k):
    """Check every deletion by integration on paths of consecutive items."""
    ans = set()
    for drop in drops:
        adj = [[] for _ in range(k)]
        for j, line in enumerate(S):
            if j in drop:
                continue
            for a,b,v in zip(line, line[1:], np.diff(y[j])):
                adj[a].append((b,int(v)))
                adj[b].append((a,-int(v)))
        stack = [0]
        x = {0: 0}
        ok = True
        while stack:
            u = stack.pop()
            for v,d in adj[u]:
                if v not in x:
                    stack.append(v)
                    x[v] = x[u]+d
                ok &= x[v] == x[u]+d
        assert len(x) == k
        if ok:
            ans.add(tuple(x[j] for j in range(k)))
    return ans


def gauss_seidel(A, b, target):
    """Iterative, pinned-coordinate Gaussian check on a deterministic subsample."""
    v = np.zeros_like(b)
    for step in range(6000):
        for j in range(len(v)):
            v[j] += (b[j]-A[j]@v)/A[j,j]
        if step % 10 == 0 and np.max(np.abs(A@v-b)) < 1e-9:
            break
    else:
        raise ArithmeticError('Gauss-Seidel did not converge')
    assert np.max(np.abs(v-target)) < 1e-6


class Reference:
    def __init__(self, k, t):
        self.S = S = groups(k, t)
        self.k, self.t = k, t
        m, r = S.shape
        assert np.all(np.bincount(S.ravel()) == t+1)
        # r times the centered normal equations, assembled one edge at a
        # time. Pin vertex 0 explicitly, with no rank-one gauge penalty.
        L = np.zeros((m, k, k))
        for j, row in enumerate(S):
            for u, v in itertools.combinations(row, 2):
                L[j,u,u] += 1
                L[j,v,v] += 1
                L[j,u,v] -= 1
                L[j,v,u] -= 1
        self.L = L[:, 1:, 1:]
        self.A = self.L.sum(0)
        self.drop = np.asarray(list(itertools.combinations(range(m), t)))
        self.kept = np.ones((len(self.drop), m), dtype=bool)
        self.kept[np.arange(len(self.drop))[:,None], self.drop] = False
        systems = self.A-self.L[self.drop].sum(1)
        self.inverse = np.linalg.inv(systems)
        assert np.max(abs(self.inverse @ systems - np.eye(k-1))) < 1e-10
        if k == 25:
            self.static = groups(k, t, True)
            self.paths = static_paths(self.static, t)

    def fit(self, reports, sample):
        y = np.stack(reports)
        S, k = self.S, self.k
        m, r = S.shape
        rhs = np.zeros((m, k))
        rhs[np.arange(m)[:,None], S] = r*y - y.sum(1)[:,None]
        rhs = rhs[:,1:]
        b = rhs.sum(0)
        g = np.zeros(k)
        g[1:] = np.linalg.solve(self.A, b)
        h = g.copy()
        for _ in range(10):
            resid = h[S]-y
            resid -= resid.mean(1)[:,None]
            rms = np.linalg.norm(resid, axis=1)/math.sqrt(r)
            w = 1/np.clip(rms, 1., None)
            h[1:] = np.linalg.solve(np.einsum('i,ijk->jk', w, self.L), w@rhs)
        # Every transcript has a zero-residual trim solution. Enumerate
        # all optimal fits, including ties, then check in integer arithmetic.
        fits = np.zeros((len(self.drop),k))
        fits[:,1:] = np.einsum('ijk,ik->ij', self.inverse, b-rhs[self.drop].sum(1))
        xi = np.rint(fits).astype(np.int64)
        keep = ~np.any((np.ptp(xi[:, S]-y, axis=2) != 0) & self.kept, axis=1)
        assert keep.any() and np.max(np.abs(fits[keep]-xi[keep])) < 1e-6
        options = set(map(tuple, xi[keep]))
        if sample:
            gauss_seidel(self.A, b, g[1:])
            assert options == path_list(S, y, self.drop, k)
            STATS['gauss_seidel_and_path_lists'] += 1
        return g-g.mean(), h-h.mean(), np.asarray(sorted(options))

    def select_top(self, C, y, disagree):
        # A feasible affine candidate can originate exactly from the classes
        # on which it matches every report. First such class wins the tie.
        if self.k == 25:
            agree = ~disagree.reshape(len(C), -1, 5).any(2)
            assert agree.any(1).all() and np.all(agree.sum(0) <= 1)
            return C[agree.argmax(1).argmin()]
        # In a star sweep each edge ultimately belongs to the last retained
        # endpoint that writes it. The reference star fixes a common offset.
        # Test which candidate agrees on all final writes in each sweep.
        S = self.S
        delta = np.asarray(y)[None,:,:]-C[:, S]
        for omitted in range(5):
            ref = min(set(range(5))-{omitted})
            valid = ~disagree[:,ref].copy()
            for v in range(5):
                if v in (omitted, ref):
                    continue
                owns = [u in (omitted,ref) or u < v for u in range(5) if u != v]
                valid &= np.ptp(delta[:,v,owns], axis=1) == 0
            if valid.any():
                assert valid.sum() == 1
                return C[valid.argmax()]
        raise ArithmeticError('no feasible star sweep')

    def audit(self, C, y, x):
        assert 1 <= len(C) <= self.t+1
        assert np.any(np.all(C == x-x[0], axis=1))
        disagree = np.ptp(C[:,self.S]-np.asarray(y), axis=2) != 0
        assert np.all(disagree.sum(1) <= self.t)
        if len(C) == 1:
            return C[0], [], C[0], []
        # Find the exceptional item by removing each coordinate in turn.
        m = C-C[0]
        u, = [u for u in range(self.k) if not np.ptp(np.delete(m,u,axis=1),axis=1).any()]
        a = 1 if u == 0 else 0
        extra = [np.array([u,a])]*self.t
        pair = x[u]-x[a]
        cost = disagree.sum(1) + self.t*(C[:,u]-C[:,a] != pair)
        winner, = C[cost <= self.t]
        assert np.array_equal(winner, x-x[0])
        if len(set(head(order(z)) for z in C)) == 1:
            return winner, extra, self.select_top(C, y, disagree), []
        return winner, extra, winner, extra


def static_paths(S, t):
    """Independent 2t+1 packet-disjoint differences from 0 to every item.

    Use a direct packet when present, then cyclically match the remaining
    classes at the two endpoints. Their lines meet in one intermediate item.
    """
    A = S.reshape(-1, 5, 5)
    coef = np.zeros((25, 2*t+1, len(S), 5), dtype=np.int64)
    for u in range(1,25):
        at_u = [5*c+int(np.nonzero(B == u)[0][0]) for c,B in enumerate(A)]
        at_0 = [5*c+int(np.nonzero(B == 0)[0][0]) for c,B in enumerate(A)]
        free = [i for i in range(len(A)) if at_u[i] != at_0[i]]
        used = set()
        for i,j in enumerate(at_u):
            used.add(j)
            path = coef[u,i]
            path[j,S[j] == u] += 1
            if i not in free:
                path[j,S[j] == 0] -= 1
                continue
            h = at_0[free[(free.index(i)+1) % len(free)]]
            used.add(h)
            v, = set(S[h]) & set(S[j])
            path[j,S[j] == v] -= 1
            path[h,S[h] == v] += 1
            path[h,S[h] == 0] -= 1
        assert len(used) == len(A)+len(free)
    return coef.reshape(25, 2*t+1, -1)


def control(k, t, name, x, lengths, i, w):
    """Reconstruct controls from the feasible budgets of repeated blocks."""
    cap = 4 if k == 10 else 5
    absolute = name in ('absolute', 'direct')
    if absolute:
        parts = np.array_split(np.arange(k), k//cap) if k == 25 else [
            np.arange(4), np.arange(4,8), np.arange(8,10)]
    else:
        parts = [np.array((0, *row)) for row in np.arange(1,k).reshape(-1,cap-1)]
    repeat = {'direct':1, 'absolute':t+1, 'anchor':t+1, 'static':2*t+1}[name]
    req = [part for part in parts for _ in range(repeat)]
    y, hit = faulted(x, req, i, w, t, absolute)
    extra = []
    if name == 'direct':
        z = np.concatenate(y)
    else:
        blocks = [y[j:j+repeat] for j in range(0,len(y),repeat)]
        hist = [Counter(tuple(a if absolute else a-a[0]) for a in block) for block in blocks]
        lower = [repeat-max(h.values()) for h in hist]
        assert sum(lower) <= t
        z = np.zeros(k, dtype=np.int64)
        for part, h, low in zip(parts,hist,lower):
            budget = t - (sum(lower)-low)
            if name == 'static':
                choice, = [a for a,n in h.items() if 2*n > repeat]
            else:
                # Enumerate surviving complete block values. A second-stage
                # check is honest under all five simulated first-wave threats.
                checks = []
                while True:
                    opts = [a for a,n in h.items() if repeat-n +
                            sum(a[d] != value for d,value in checks) <= budget]
                    assert opts
                    if len(opts) == 1:
                        choice, = opts
                        break
                    d = next(j for j in range(len(part)) if opts[0][j] != opts[1][j])
                    extra.append(part[[d]] if absolute else part[[0,d]])
                    checks.append((d,x[part[d]] if absolute else x[part[d]]-x[0]))
                    assert len(extra) <= t
            z[part] = choice
        assert np.array_equal(z-z[0], x-x[0])
    return z, charge(lengths, req, hit, extra, 1+len(extra), absolute), hit


def rerun(ref, x, lengths, i, w, sample):
    k, t = ref.k, ref.t
    for method in ('absolute', 'anchor', 'direct'):
        z, price, hit = control(k,t,method,x,lengths,i,w)
        yield method, [z], price, hit
    if k == 10:
        z, price, hit = control(k,t,'static',x,lengths,i,w)
    else:
        y, hit = faulted(x,ref.static,i,w,t)
        votes = ref.paths @ np.asarray(y).ravel()
        assert np.all((votes == (x-x[0])[:,None]).sum(1) > t)
        z = np.sort(votes, axis=1)[:,t]
        price = charge(lengths, ref.static, hit)
    yield 'static', [z], price, hit
    y, hit = faulted(x, ref.S, i, w, t)
    g, h, C = ref.fit(y, sample)
    full, check, top, short = ref.audit(C, y, x)
    common = charge(lengths, ref.S, hit)
    yield 'gbp', [g], common, hit
    yield 'huber', [h], common, hit
    yield 'trim', C, common, hit
    price = charge(lengths, ref.S, hit, check, 1+bool(check))
    yield 'matched', [full], price, hit
    yield 'audit', [full], price, hit
    yield 'top', [top], charge(lengths, ref.S, hit, short, 1+bool(short)), hit
    STATS['ambiguous_trim'] += len(C) > 1
    STATS['top_saved_waves'] += bool(check) and not short
    STATS['full_checks'] += len(check)


def read_panel(path, n):
    rows = {}
    with path.open(newline='') as f:
        reader = csv.reader(f)
        assert next(reader) == HEADER
        for row in reader:
            assert len(row) == len(HEADER)
            key = (int(row[0]), row[1], row[2])
            assert key not in rows
            a = tuple(map(float,row[3:10]))
            assert all(math.isfinite(v) and 0 <= v <= 1+1e-12 for v in a)
            assert set(a[4:]) <= {0.,1.}
            rows[key] = (a[0], *a[4:]), a[1:4], tuple(map(int,row[10:]))
    assert len(rows) == n*len(WORLDS)*len(NAMES)
    return rows


def close(a,b):
    return abs(a-b) <= 1e-11


def verify(d, ds, model, ref):
    n,k = TASKS[ds]
    path = ROOT / f'{ds}-{model}-{ref.t}.csv'
    rows = read_panel(path, n)
    sums = Counter()
    costs = Counter()
    all_hits = Counter()
    for i in range(n):
        x = d['code'][i].astype(np.int64)
        lengths = d['lengths'][i].astype(np.int64)
        metric = Metrics(d,i,x)
        sums['quantized'] += metric.base
        sums['raw'] += metric.raw
        sums['lexical'] += metric.lex
        sums['quantized_quality_change'] += int(not close(metric.raw,metric.base))
        for w in WORLDS:
            ids = (i,w)
            assert rows[ids+('matched',)] == rows[ids+('audit',)], (path, ids)
            for method, candidates, price, hits in rerun(ref,x,lengths,i,w,
                                                          i in (0, n//2, n-1)):
                key = ids + (method,)
                obs, base, charge_record = rows.pop(key)
                assert all(close(a,b) for a,b in zip(base, (metric.base,metric.raw,metric.lex))), (path,key,base)
                assert price == charge_record, (path,key,price,charge_record)
                expected = [metric(v) for v in candidates]
                assert any(close(obs[0], v[0]) and obs[1:] == v[1:] for v in expected), (
                    path,key,'quality/exact/keep/winner',obs,expected)
                if w == 'clean':
                    assert obs[1:] == (1.,1.,1.) and close(obs[0],metric.base)
                if method in ('audit', 'matched', 'anchor', 'absolute', 'static'):
                    assert obs[1:] == (1.,1.,1.) and close(obs[0],metric.base)
                if method == 'top':
                    assert obs[2] == 1. and close(obs[0],metric.base)
                if method == 'audit':
                    assert price[1] <= len(ref.S) + ref.t and price[5] <= 2
                    all_hits[w+'-charged'] += hits[0]
                    all_hits[w+'-effective'] += hits[1]
                if method == 'trim' and len(candidates) > 1:
                    STATS['trim_multiple_metric_tuples'] += len(set(expected)) > 1
                costs[method] += price[1]
                FLIP[(method, w)] += hits[0]-hits[1]
                STATS['verified_rows'] += 1
            STATS['query_worlds'] += 1
    assert not rows
    print(json.dumps(dict(file=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                     queries=n, unique_uids=len(set(d['uid'])),
                     queries_with_raw_quality_change=sums.pop('quantized_quality_change'),
                     means={a:b/n for a,b in sums.items()}, total_requests=dict(costs),
                     audit_hits=dict(all_hits)), sort_keys=True), flush=True)


def main():
    references = {(k,t):Reference(k,t) for k,t in ((10,1),(25,1),(25,2))}
    for ds, (_,k) in TASKS.items():
        for model in ('mini','bge'):
            d = read_data(ds,model)
            for t in ([1] if k == 10 else [1,2]):
                verify(d, ds, model, references[k,t])
    assert STATS['verified_rows'] == 175800
    assert STATS['gauss_seidel_and_path_lists'] == 150
    print('Summary', json.dumps(dict(STATS), sort_keys=True))
    print('Charged but unchanged packets', json.dumps({m+'/'+w:c for (m,w),c in FLIP.items() if c},sort_keys=True))
    print('PASS retrieval',flush=True)


if __name__ == '__main__':
    main()
