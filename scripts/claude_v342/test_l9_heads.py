"""test_l9_heads.py (Claude, 2026-12-03): CPU tests of ladder L9 (D8-99): the exact Gaussian solve against an independent numpy construction of the energy,
the reduction to the plain sum, the gauge invariance, Gaussian belief propagation against the exact solve (trees and loops), the cache round trip and the
batching, the readouts, a synthetic problem on which learned precisions must beat the sum, and the CLI end to end.
python -B -m pytest scripts/claude_v342/test_l9_heads.py -q -p no:cacheprovider"""
import json
import os
import subprocess
import sys
import tempfile

os.environ['CUDA_VISIBLE_DEVICES'] = ''                                       # never the machine's GPU
import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import l9_heads as L9  # noqa: E402

RUNNER = os.path.join(HERE, 'l9_heads.py')
T = torch.from_numpy


# ---------------------------------------------------------------- helpers: random problems, padding, the energy written out term by term
def random_problem(rng, K, N=4, F=2, pairs=True):
    pq = L9.all_pairs(K) if pairs else []
    return dict(K=K, s=2 * rng.randn(F, N, K), w=np.exp(rng.uniform(-1.5, 1.0, (F, N, K))), pairs=pq, d=2 * rng.randn(N, len(pq)), u=np.exp(rng.uniform(-1.5, 1.0, (N, len(pq)))))


def pad(probs, rng=None, dtype=np.float64):
    """the padded batch tensors of fg_solve / gbp; with rng the padded slots are filled with garbage that the solver must ignore"""
    B, (F, N), Km, Qm = len(probs), probs[0]['s'].shape[:2], max(p['K'] for p in probs), max(len(p['pairs']) for p in probs)
    s, w = (np.zeros((B, F, N, Km)) for _ in range(2))
    d, u = (np.zeros((B, N, Qm)) for _ in range(2))
    cm, pa, pb = np.zeros((B, Km), dtype=bool), np.zeros((B, Qm), dtype=np.int64), np.zeros((B, Qm), dtype=np.int64)
    if rng is not None:
        s, w, d, u = 1e3 * rng.randn(*s.shape), 7.0 + rng.rand(*w.shape), 1e3 * rng.randn(*d.shape), 5.0 + rng.rand(*u.shape)
    for j, p in enumerate(probs):
        K, Q = p['K'], len(p['pairs'])
        cm[j, :K] = True
        s[j, :, :, :K], w[j, :, :, :K], d[j, :, :Q], u[j, :, :Q] = p['s'], p['w'], p['d'], p['u']
        if Q:
            pa[j, :Q], pb[j, :Q] = np.asarray(p['pairs']).T
        if rng is not None and K < Km and Q < Qm:                               # some padded pairs point at padded candidates instead of (0, 0)
            pa[j, Q], pb[j, Q] = 0, Km - 1
    return [T(s.astype(dtype)), T(w.astype(dtype)), T(cm)], dict(pa=T(pa), pb=T(pb), d=T(d.astype(dtype)), u=T(u.astype(dtype)))


def energy(theta, b, p, kappa, lam0=1.0):
    E = 0.5 * lam0 * float(np.sum(theta ** 2)) + 0.5 * kappa * float(np.sum(b ** 2))
    F, N, K = p['s'].shape
    for f in range(F):
        for i in range(N):
            for c in range(K):
                E += 0.5 * p['w'][f, i, c] * (p['s'][f, i, c] - theta[c] - b[i]) ** 2
    for i in range(N):
        for q, (a, c) in enumerate(p['pairs']):
            E += 0.5 * p['u'][i, q] * (p['d'][i, q] - (theta[a] - theta[c])) ** 2
    return E


def solve_from_energy(p, kappa, lam0=1.0):
    """the minimiser and the covariance straight from the energy: a quadratic is fixed by its values at 0, e_i and e_i + e_j (no matrix is assembled by hand)"""
    K, N = p['K'], p['s'].shape[1]
    n = K + N
    I = np.eye(n)

    def E(x):
        return energy(x[:K], x[K:], p, kappa, lam0)
    E0, Ei = E(np.zeros(n)), np.array([E(I[i]) for i in range(n)])
    H = np.array([[E(I[i] + I[j]) - Ei[i] - Ei[j] + E0 for j in range(n)] for i in range(n)])
    g = Ei - E0 - 0.5 * np.diag(H)
    x = np.linalg.solve(H, -g)
    return x[:K], np.diag(np.linalg.inv(H))[:K], x[K:]


def write_synth(tmp, splits, d=16, families=L9.FAMILIES, **kw):
    for name, (n, seed) in splits.items():
        meta, rows, arrays = L9.synth_split(n, d=d, seed=seed, families=families, **kw)
        L9.write_cache(tmp, name, meta, rows, arrays)
    return tmp


# ---------------------------------------------------------------- 1. the exact solve
def test_exact_solve_matches_energy():
    rng = np.random.RandomState(0)
    for F, kappa in ((1, 1.0), (2, 0.3), (2, 5.0), (1, 1e-6)):
        probs = [random_problem(rng, K, F=F, pairs=bool(j % 3)) for j, K in enumerate([1, 2, 3, 4, 5, 6, 1, 3, 6, 2])]
        (s, w, cm), pk = pad(probs, rng)
        mean, var, bm = L9.fg_solve(s, w, cm, kappa, return_b=True, **pk)
        assert mean.dtype == torch.float64 and mean.shape == cm.shape and var.shape == cm.shape and bm.shape == (len(probs), 4)
        for j, p in enumerate(probs):
            m_ref, v_ref, b_ref = solve_from_energy(p, kappa)
            K = p['K']
            assert np.abs(mean[j, :K].numpy() - m_ref).max() < 1e-8 and np.abs(var[j, :K].numpy() - v_ref).max() < 1e-8 and np.abs(bm[j].numpy() - b_ref).max() < 1e-8
            assert float(mean[j, K:].abs().sum()) == 0.0 and np.allclose(var[j, K:].numpy(), 1.0)       # padded candidates: the prior N(0, 1 / lambda0)
            (s1, w1, c1), p1 = pad([p])                                                               # alone, without padding: the same numbers
            m1, v1 = L9.fg_solve(s1, w1, c1, kappa, **p1)
            assert (m1[0] - mean[j, :K]).abs().max() < 1e-10 and (v1[0] - var[j, :K]).abs().max() < 1e-10
            x = np.concatenate([m_ref, b_ref])                                                        # and it is the minimum of the energy
            e0 = energy(x[:K], x[K:], p, kappa)
            assert all(energy(*np.split(x + 1e-3 * rng.randn(len(x)), [K]), p, kappa) > e0 for _ in range(5))
    # float32 inputs: computed in float64, returned in float32; a per-question kappa; lambda0 other than 1
    probs = [random_problem(rng, K) for K in (2, 5, 3)]
    (s, w, cm), pk = pad(probs, rng, np.float32)
    mean, var = L9.fg_solve(s, w, cm, torch.tensor([0.5, 2.0, 1.0]), lambda0=2.0, **pk)
    assert mean.dtype == torch.float32
    for j, (p, kap) in enumerate(zip(probs, (0.5, 2.0, 1.0))):
        m_ref, v_ref, _ = solve_from_energy(p, kap, lam0=2.0)
        assert np.abs(mean[j, :p['K']].numpy() - m_ref).max() < 1e-4 and np.abs(var[j, :p['K']].numpy() - v_ref).max() < 1e-4
    # no unary family at all (Bradley-Terry): the offsets decouple and stay at 0
    p = random_problem(rng, 4, F=0)
    (s, w, cm), pk = pad([p])
    mean, var, bm = L9.fg_solve(s, w, cm, 1.0, return_b=True, **pk)
    m_ref, v_ref, _ = solve_from_energy(p, 1.0)
    assert np.abs(mean[0].numpy() - m_ref).max() < 1e-9 and np.abs(var[0].numpy() - v_ref).max() < 1e-9 and float(bm.abs().max()) == 0.0


def test_exact_solve_is_differentiable():
    rng = np.random.RandomState(1)
    (s, w, cm), pk = pad([random_problem(rng, 3), random_problem(rng, 2)], rng)
    lw, lu, lk = w.log().requires_grad_(True), pk['u'].log().requires_grad_(True), torch.tensor(0.2, dtype=torch.float64, requires_grad=True)

    def f(lw, lu, lk, s, d):
        mean, var = L9.fg_solve(s, lw.exp(), cm, lk.exp(), pk['pa'], pk['pb'], d, lu.exp())
        return torch.cat([mean, var], 1)
    assert torch.autograd.gradcheck(f, (lw, lu, lk, s.clone().requires_grad_(True), pk['d'].clone().requires_grad_(True)), eps=1e-6, atol=1e-5)
    g = torch.autograd.grad(f(lw, lu, lk, s, pk['d']).sum(), (lw, lu))
    assert float(g[0][1, :, :, 2:].abs().sum()) == 0.0 and float(g[1][1, :, 1:].abs().sum()) == 0.0   # nothing flows into padded candidates / pairs


# ---------------------------------------------------------------- 2. the reduction to SUM
def test_reduces_to_sum():
    rng = np.random.RandomState(2)
    B, N, Km = 500, 4, 6
    K = rng.randint(1, Km + 1, B)
    cm = np.arange(Km)[None, :] < K[:, None]
    s = (3 * rng.randn(B, 1, N, Km)).astype(np.float32)
    tot = np.where(cm, s[:, 0].astype(np.float64).sum(1), -np.inf)
    order = np.argsort(-tot, 1, kind='stable')
    for kappa in (1e9, 1.0, 1e-6):                                              # any kappa: with equal precisions and full scoring the gauge is a no-op (memo 3.8)
        mean, var = L9.fg_solve(T(s).double(), torch.full((B, 1, N, Km), 0.37, dtype=torch.float64), T(cm), kappa)
        mu = np.where(cm, mean.numpy(), -np.inf)
        assert np.array_equal(L9.pick_first(mu), np.argmax(tot, 1)) and np.array_equal(np.argsort(-mu, 1, kind='stable'), order)
        v = np.where(cm, var.numpy(), np.nan)
        assert np.nanmax(np.nanmax(v, 1) - np.nanmin(v, 1)) < 1e-12              # equal posterior variances over the real candidates
    mean, _ = L9.fg_solve(T(s).double(), torch.full((B, 1, N, Km), 0.37, dtype=torch.float64), T(cm), 1e9)
    assert np.abs(np.where(cm, mean.numpy() - 0.37 * np.where(cm, tot, 0.0) / (1.0 + N * 0.37), 0.0)).max() < 1e-6    # mu_c = w S(c) / (lambda0 + N w)
    # the same through the model and the batching: an untrained homoscedastic FG-U picks what SUM picks, at the initial kappa and at a very large one
    with tempfile.TemporaryDirectory() as tmp:
        sp = L9.Split(L9.load_cache(write_synth(tmp, dict(val=(300, 3))), 'val'))
        sum_pick = L9.pick_first(L9.masked(sp.dense('u').sum(1), sp.cm))
        model = L9.FGHeads(sp.d, ('u',))
        for lk in (0.0, 11.0):
            with torch.no_grad():
                model.log_kappa.fill_(lk)
            assert np.array_equal(L9.pick_first(L9.predict(model, sp)['score']), sum_pick)
        het = L9.FGHeads(sp.d, ('u', 'p'), het=True)                            # zero-initialised heads: the heteroscedastic model starts at the homoscedastic one
        hom = L9.FGHeads(sp.d, ('u', 'p'))
        a, b = L9.predict(het, sp), L9.predict(hom, sp)
        assert np.allclose(a['score'], b['score']) and abs(a['loss'] - b['loss']) < 1e-9 and np.allclose(a['logp']['u'], 0.0) and np.allclose(a['logp']['p'], 0.0)


# ---------------------------------------------------------------- 3. the gauge: an agent's constant offset
def test_agent_offset_invariance():
    rng = np.random.RandomState(4)
    probs = [random_problem(rng, K, F=F) for F in (2,) for K in (2, 3, 4, 5, 6, 2, 4, 6)]
    (s, w, cm), pk = pad(probs)
    s2 = s.clone()
    s2[:, :, 1, :] += 5.0                                                       # every score of agent 1 (all families) shifted by a constant
    m1, _, b1 = L9.fg_solve(s, w, cm, 1e-9, return_b=True, **pk)
    m2, _, b2 = L9.fg_solve(s2, w, cm, 1e-9, return_b=True, **pk)
    assert (m1 - m2).abs().max() < 1e-6 and (b2[:, 1] - b1[:, 1] - 5.0).abs().max() < 1e-6       # the offset b_1 absorbs it, theta does not move
    o1, o2 = np.argsort(-np.where(cm.numpy(), m1.numpy(), -np.inf), 1, kind='stable'), np.argsort(-np.where(cm.numpy(), m2.numpy(), -np.inf), 1, kind='stable')
    assert np.array_equal(o1, o2)
    m3, _ = L9.fg_solve(s2, w, cm, 1e6, **pk)                                    # with a stiff gauge the same shift does move the means
    m0, _ = L9.fg_solve(s, w, cm, 1e6, **pk)
    assert (m3 - m0).abs().max() > 0.05


# ---------------------------------------------------------------- 4. Gaussian belief propagation
def test_gbp_matches_exact():
    rng = np.random.RandomState(5)
    # a tree (K = 1, one unary family: a star around theta): means and variances exact after a few sweeps
    (s, w, cm), pk = pad([random_problem(rng, 1, F=1) for _ in range(4)])
    mean, var, bm = L9.fg_solve(s, w, cm, 0.8, return_b=True, **pk)
    res = L9.gbp(s, w, cm, 0.8, **pk)
    assert bool(res.converged.all()) and int(res.iters.max()) <= 4
    assert (res.mean - mean).abs().max() < 1e-10 and (res.var - var).abs().max() < 1e-10 and (res.b_mean - bm).abs().max() < 1e-10
    # a loopy graph: K = 4, all 6 pairs, 4 agents, two unary families
    (s, w, cm), pk = pad([random_problem(rng, 4) for _ in range(6)])
    mean, var, bm = L9.fg_solve(s, w, cm, 1.0, return_b=True, **pk)
    for damping in (0.0, 0.3):
        res = L9.gbp(s, w, cm, 1.0, damping=damping, **pk)
        assert bool(res.converged.all()) and res.iters.dtype == torch.int64 and 2 < int(res.iters.min()) and int(res.iters.max()) < 2000
        assert (res.mean - mean).abs().max() < 1e-6 and (res.b_mean - bm).abs().max() < 1e-6       # the brief asks for 1e-4
        assert bool((res.var <= var + 1e-9).all()) and float((var - res.var).max()) > 1e-4          # loopy beliefs are over-confident, the means are exact
    # a padded batch of every K with garbage in the padded slots; no pairs at all; an iteration cap that is too small is reported
    probs = [random_problem(rng, K, F=F) for F in (1,) for K in (1, 2, 3, 4, 5, 6, 3, 1)]
    (s, w, cm), pk = pad(probs, rng)
    mean, _, bm = L9.fg_solve(s, w, cm, 0.5, return_b=True, **pk)
    res = L9.gbp(s, w, cm, 0.5, **pk)
    assert bool(res.converged.all()) and (res.mean - mean).abs().max() < 1e-6 and (res.b_mean - bm).abs().max() < 1e-6 and float(res.mean[~cm].abs().sum()) == 0.0
    mean, _ = L9.fg_solve(s, w, cm, 0.5)
    res = L9.gbp(s, w, cm, 0.5)
    assert bool(res.converged.all()) and (res.mean - mean).abs().max() < 1e-6
    res = L9.gbp(s, w, cm, 0.5, max_iters=3, **pk)
    assert not bool(res.converged.all()) and int(res.iters.max()) == 3


# ---------------------------------------------------------------- 5. the cache and the batching
def test_cache_round_trip_and_batching():
    with tempfile.TemporaryDirectory() as tmp:
        meta, rows, arrays = L9.synth_split(60, d=8, seed=7)
        ip, fp = L9.write_cache(tmp, 'val', meta, rows, arrays)
        assert os.path.basename(ip) == 'index_val.json' and os.path.basename(fp) == 'feats_val.npz' and sorted(os.listdir(tmp)) == ['feats_val.npz', 'index_val.json']
        with pytest.raises(FileExistsError):
            L9.write_cache(tmp, 'val', meta, rows, arrays)                      # never overwrite
        c = L9.load_cache(tmp, 'val')
        assert (c.n_agents, c.d, c.families, c.split, c.seed, len(c)) == (4, 8, ['u', 'u2', 'p'], 'val', 7, 60)
        assert set(c.index) >= {'n_agents', 'seed', 'split', 'd', 'families', 'rows'} and all(set(L9.ROW_KEYS) <= set(r) for r in c.rows)
        assert {k: str(v.dtype) for k, v in c.arrays.items()} == dict(u_s='float32', u_h='float16', u0_s='float32', u2_s='float32', u2_h='float16', p_d='float32', p_h='float16')
        for k, v in arrays.items():
            assert c.arrays[k].shape == v.shape and np.array_equal(c.arrays[k], v.astype(L9.DTYPES[k]))
        U = C = P = 0
        for r in c.rows:                                                        # the offsets are the running sums, the pairs all a < b
            K, Q = r['K'], len(r['pairs'])
            assert (r['u_off'], r['c_off'], r['p_off']) == (U, C, P) and r['pairs'] == [[a, b] for a in range(K) for b in range(a + 1, K)] and Q == K * (K - 1) // 2
            U, C, P = U + 4 * K, C + K, P + 4 * Q
        assert (U, C, P) == (len(c.arrays['u_s']), len(c.arrays['u0_s']), len(c.arrays['p_d']))
        assert {r['K'] for r in c.rows} >= {1, 2, 3}
        # the batch tensors address the cache as documented: unary item (r, i, c) at u_off + i*K + c, pair item (r, i, q) at p_off + i*Q + q
        sp = L9.Split(c)
        idx = np.array([5, 0, 17, 33, 2, 58])
        bt = sp.batch(idx, ('u', 'u2', 'p'), ('u', 'u2', 'p'))
        B, N, Km, Qm = bt['B'], bt['N'], bt['K'], bt['Q']
        assert (B, N) == (6, 4) and Km == max(c.rows[j]['K'] for j in idx) and Qm == Km * (Km - 1) // 2
        assert bt['cmask'].shape == (B, Km) and bt['s']['u'].shape == (B, N, Km) and bt['p_d'].shape == (B, N, Qm, 2) and bt['pa'].shape == (B, Qm) and bt['u0'].shape == (B, Km)
        M, Mp = sum(4 * c.rows[j]['K'] for j in idx), sum(4 * len(c.rows[j]['pairs']) for j in idx)
        assert bt['h']['u'].shape == (M, 8) and bt['h']['u2'].shape == (M, 8) and bt['h']['p'].shape == (Mp, 2, 8) and bt['u_dst'].shape == (M,) and bt['p_dst'].shape == (Mp,)
        hu = torch.zeros(B * N * Km, 8).index_copy(0, bt['u_dst'], bt['h']['u']).view(B, N, Km, 8)
        hp = torch.zeros(B * N * max(Qm, 1), 2, 8).index_copy(0, bt['p_dst'], bt['h']['p']).view(B, N, max(Qm, 1), 2, 8)
        for b, j in enumerate(idx):
            r = c.rows[j]
            K, Q = r['K'], len(r['pairs'])
            assert bt['cmask'][b].tolist() == [True] * K + [False] * (Km - K) and bt['labels'][b, :K].tolist() == r['labels'] and bt['tops'][b].tolist() == r['tops']
            assert bt['informed'][b].nonzero().flatten().tolist() == r['informed'] and bt['qmask'][b].tolist() == [True] * Q + [False] * (Qm - Q)
            assert float(bt['s']['u'][b, :, K:].abs().sum()) == 0.0 and float(bt['p_d'][b, :, Q:].abs().sum()) == 0.0
            for i in range(N):
                for k in range(K):
                    assert float(bt['s']['u'][b, i, k]) == c.arrays['u_s'][r['u_off'] + i * K + k] and float(bt['s']['u2'][b, i, k]) == c.arrays['u2_s'][r['u_off'] + i * K + k]
                    assert np.array_equal(hu[b, i, k].numpy(), c.arrays['u_h'][r['u_off'] + i * K + k].astype(np.float32))
                    assert float(bt['u0'][b, k]) == c.arrays['u0_s'][r['c_off'] + k]
                for q, (a, bb) in enumerate(r['pairs']):
                    assert (int(bt['pa'][b, q]), int(bt['pb'][b, q])) == (a, bb) and np.array_equal(bt['p_d'][b, i, q].numpy(), c.arrays['p_d'][r['p_off'] + i * Q + q])
                    assert np.array_equal(hp[b, i, q].numpy(), c.arrays['p_h'][r['p_off'] + i * Q + q].astype(np.float32))
        raw = sp.dense('p_raw')
        assert np.allclose(sp.dense('p'), (raw[..., 0] - raw[..., 1]) / 2) and sp.dense('u').shape == (60, 4, sp.Kg)
        row, ag = sp.item_agent('u')
        assert all(c.rows[row[x]]['u_off'] + ag[x] * c.rows[row[x]]['K'] <= x < c.rows[row[x]]['u_off'] + (ag[x] + 1) * c.rows[row[x]]['K'] for x in range(0, len(row), 7))
        # the optional families: a cache with u only, and with u + p
        m1, r1, a1 = L9.synth_split(20, d=8, seed=8, families=('u',))
        L9.write_cache(tmp, 'fresh', m1, r1, a1)
        c1 = L9.load_cache(tmp, 'fresh')
        assert c1.families == ['u'] and sorted(c1.arrays) == ['u0_s', 'u_h', 'u_s']
        m2, r2, a2 = L9.synth_split(20, d=8, seed=9, families=('u', 'p'))
        L9.write_cache(tmp, 'heads', dict(m2, families=None), r2, a2)
        assert L9.load_cache(tmp, 'heads').families == ['u', 'p']
        with pytest.raises(ValueError):
            L9.check_cache(dict(c1.index, families=['u', 'p']), c1.arrays)      # a family is listed, its arrays are not there
        with pytest.raises(ValueError):
            L9.check_cache(dict(c1.index, d=9), c1.arrays)                      # the hidden size of the index against the arrays
        # validation: shapes, offsets, pairs, tops, families, non-finite values; nothing is left behind by a refused write
        def refused(mutate, families=L9.FAMILIES):
            m, r, a = L9.synth_split(12, d=8, seed=10, families=families)
            mutate(m, r, a)
            before = sorted(os.listdir(tmp))
            with pytest.raises(ValueError):
                L9.write_cache(tmp, 'bad', m, r, a)
            assert sorted(os.listdir(tmp)) == before
        refused(lambda m, r, a: a.update(u_s=a['u_s'][:-1]))
        refused(lambda m, r, a: a.update(u_h=a['u_h'][:, :-1]))
        refused(lambda m, r, a: a.update(p_d=a['p_d'][:, :1]))
        refused(lambda m, r, a: r[3].update(u_off=r[3]['u_off'] + 1))
        refused(lambda m, r, a: r[5].update(c_off=r[4]['c_off']))
        refused(lambda m, r, a: [x for x in r if x['K'] > 1][0].update(p_off=10 ** 6))
        refused(lambda m, r, a: [x for x in r if x['K'] > 1][0].update(pairs=[[1, 0]] + [x for x in r if x['K'] > 1][0]['pairs'][1:]))
        refused(lambda m, r, a: r[0].update(tops=[99, 0, 0, 0]))
        refused(lambda m, r, a: r[1].update(id=r[0]['id']))
        refused(lambda m, r, a: r[2].pop('gold'))
        refused(lambda m, r, a: a.pop('u2_h'))
        refused(lambda m, r, a: m.update(families=['u', 'u2', 'p']), families=('u', 'p'))
        refused(lambda m, r, a: a['u_s'].__setitem__(0, np.nan))
        refused(lambda m, r, a: a['u_h'].__setitem__((0, 0), 1e6))                # overflows float16
        rows3 = [dict(id='a', gold='x', owner='none', informed=[], union=['x', 'y', 'z'], labels=[1.0, 0.0, 0.0], tops=[0, 1, 2, 2]), dict(id='b', gold='q', owner='agent1', informed=[1], union=['w'], labels=[0.0], tops=[0, 0, 0, 0])]
        assert L9.layout_rows(rows3, 4) == (16, 4, 12) and rows3[1]['u_off'] == 12 and rows3[1]['c_off'] == 3 and rows3[1]['p_off'] == 12 and rows3[0]['pairs'] == [[0, 1], [0, 2], [1, 2]] and rows3[1]['pairs'] == []


# ---------------------------------------------------------------- readouts
def test_readouts():
    rng = np.random.RandomState(11)
    s, y = rng.randn(200).round(1), rng.rand(200) < 0.4                         # rounded: ties
    brute = np.mean([(a > b) + 0.5 * (a == b) for a in s[y] for b in s[~y]])
    assert abs(L9.auroc(s, y) - brute) < 1e-12 and L9.auroc(s, np.ones(200)) is None and L9.auroc([0.1, 0.9], [0, 1]) == 1.0
    # the listwise loss by hand: uniform over the correct candidates, "none" at logit 0 when there is none, padded candidates out
    logits = torch.tensor([[1.0, -0.5, 9.0], [0.3, 0.2, 0.1], [2.0, 9.0, 9.0], [0.5, 1.5, 9.0]])
    cm = torch.tensor([[True, True, False], [True, True, True], [True, False, False], [True, True, False]])
    lab = torch.tensor([[1.0, 0, 0], [0, 0, 0], [1.0, 0, 0], [1.0, 1.0, 0]])
    loss, per, keep = L9.listwise_loss(logits, lab, cm)
    ref = [-np.log(np.exp(1.0) / (np.exp(1.0) + np.exp(-0.5) + 1)), -np.log(1 / (np.exp(0.3) + np.exp(0.2) + np.exp(0.1) + 1)), -np.log(np.exp(2.0) / (np.exp(2.0) + 1)),
           -0.5 * np.log(np.exp(0.5) / (np.exp(0.5) + np.exp(1.5) + 1)) - 0.5 * np.log(np.exp(1.5) / (np.exp(0.5) + np.exp(1.5) + 1))]
    assert np.allclose(per.numpy(), ref, atol=1e-6) and abs(float(loss) - np.mean(ref)) < 1e-6 and keep.tolist() == [1.0] * 4
    loss, per, keep = L9.listwise_loss(logits, lab, cm, use_none=False)
    ref = [-np.log(np.exp(1.0) / (np.exp(1.0) + np.exp(-0.5))), None, 0.0, -0.5 * np.log(np.exp(0.5) / (np.exp(0.5) + np.exp(1.5))) - 0.5 * np.log(np.exp(1.5) / (np.exp(0.5) + np.exp(1.5)))]
    assert keep.tolist() == [1.0, 0.0, 1.0, 1.0] and abs(float(loss) - (ref[0] + ref[2] + ref[3]) / 3) < 1e-6 and abs(float(per[3]) - ref[3]) < 1e-6
    # a hand-made split: 3 agents, questions with K = 3, 2, 1
    rows = [dict(id='a', gold='x', owner='agent0', informed=[0], union=['x', 'y', 'z'], labels=[1.0, 0.0, 0.0], tops=[0, 1, 1]),
            dict(id='b', gold='q', owner='agent2', informed=[1, 2], union=['p', 'q'], labels=[0.0, 1.0], tops=[0, 1, 1]),
            dict(id='c', gold='g', owner='none', informed=[0, 1], union=['w'], labels=[0.0], tops=[0, 0, 0])]
    U, C, P = L9.layout_rows(rows, 3)
    u_s = np.array([4, 0, 0, 0, 2, 1, 0, 3, 1,   2, 0, 0, 1, 1, 2,   1, 1, 1], dtype=np.float32)            # row a: agents x [x y z]; row b: agents x [p q]; row c
    dq = np.array([2, 2, 0, -1, -1, 1, -1, -1, 1,   1, -2, 0], dtype=np.float32)                           # row a: agents x pairs (0,1) (0,2) (1,2); row b: agents x (0,1)
    p_d = np.stack([dq, -dq], -1)                                               # column 0 = a shown as A, column 1 = b shown as A: d = (col0 - col1) / 2 = dq
    p_d[0] = [3.0, 1.0]                                                         # row a, agent 0, pair (0,1): both columns positive = order-inconsistent, d = 1
    with tempfile.TemporaryDirectory() as tmp:
        L9.write_cache(tmp, 't', dict(n_agents=3, seed=0, d=4), rows, dict(u_s=u_s, u_h=np.zeros((U, 4)), u0_s=np.zeros(C), p_d=p_d, p_h=np.zeros((P, 2, 4))))
        sp = L9.Split(L9.load_cache(tmp, 't'))
    ctl, picks, base = L9.controls(sp, n_boot=50)
    # sums: a [4, 5, 2] -> y (wrong), b [3, 3] -> first maximum p (wrong), c -> w (wrong)
    assert base.tolist() == [0.0, 0.0, 0.0] and ctl['sum']['em'] == 0.0 and ctl['pool_ceiling'] == round(200 / 3, 3) and ctl['sum']['cond_sel'] == 0.0 and ctl['mean_K'] == 2.0
    assert ctl['sum']['n_decidable'] == 2 and ctl['sum']['n_pairs'] == 3 and ctl['sum']['pair_acc'] == round((0 + 1 + 0.5) / 3, 4)
    # informed only: a agent 0 -> x (right); b agents 1, 2: [2, 3] -> q (right); c -> w
    assert picks['oracle_informed'].tolist() == [0, 1, 0] and ctl['oracle_informed']['em'] == round(200 / 3, 3) and ctl['oracle_informed']['cond_sel'] == 1.0
    assert ctl['oracle_informed']['diff_vs_sum'][0] == round(200 / 3, 3)
    # single agents: agent 0 picks x, p(tie -> first), w -> 1/3; agent 1: y, q, w -> 1/3; agent 2: y, q, w -> 1/3
    assert ctl['best_single']['em_agents'] == [round(100 / 3, 3)] * 3 and ctl['own_answer_em_mean'] == round(100 * 3 / 9, 3)
    # Copeland on the comparator: a (0,1): signs + - - -> y; (0,2): + - - -> z; (1,2): 0 + + -> y: y 2 wins; b: + - 0 -> tie 1/2 each -> the sum breaks it -> p
    assert picks['copeland'].tolist() == [1, 0, 0]
    # Bradley-Terry: a: g = [1 + 2 - 1 - 1 - 1 - 1, ...] ; candidate 1 collects -1 +1 +1 +0 +1 +1 = 3 -> y ; b: g = [-1, 1] -> q
    assert picks['bradley_terry'].tolist() == [1, 1, 0]
    # comparator on the decidable pairs (a: x>y, x>z; b: q>p), by role: informed a0 right, right; b1 right, b2 tie -> (1 + 1 + 1 + .5) / 4; uninformed a1, a2 wrong x2, b0 wrong
    assert ctl['comparator']['pair_acc_agent'] == dict(all=round(3.5 / 9, 4), informed=0.875, uninformed=0.0) and ctl['comparator']['n_pairs'] == 3
    assert ctl['comparator']['order_inconsistent'] == dict(all=round(1 / 12, 4), informed=round(1 / 5, 4), uninformed=0.0) and ctl['comparator']['n_items'] == 12
    assert ctl['unary']['pair_acc_agent'] == dict(all=round(4 / 9, 4), informed=1.0, uninformed=0.0) and ctl['unary']['n_pairs'] == 3
    # effective votes: independent columns -> N, identical columns -> 1, and the role sorting
    X = rng.randn(4000, 4)
    assert abs(L9.n_eff(X)[1] - 4.0) < 0.3 and abs(L9.n_eff(np.repeat(X[:, :1], 4, 1) + 1e-6 * X)[1] - 1.0) < 1e-3 and L9.n_eff(X[:2]) == (None, None)
    Y = np.stack([3 + X[:, 0], 3 + X[:, 0] + 0.1 * X[:, 1], X[:, 2], X[:, 3]], 1)    # two "informed" columns: near-copies with another mean; scattered over random positions
    R = np.zeros((4000, 4), dtype=bool)
    R[:, :2] = True
    perm = np.argsort(rng.rand(4000, 4), 1)
    rho_sorted, _ = L9.n_eff(np.take_along_axis(Y, perm, 1), np.take_along_axis(R, perm, 1))
    assert abs(rho_sorted - 1 / 6) < 0.03 and abs(L9.n_eff(np.take_along_axis(Y, perm, 1))[0] - 1 / 6) > 0.03
    d = L9.boot_diff(np.r_[np.ones(60), np.zeros(40)], np.r_[np.zeros(100)], 500, 1)
    assert d[0] == 60.0 and d[1] < 60.0 < d[2] and d == L9.boot_diff(np.r_[np.ones(60), np.zeros(40)], np.zeros(100), 500, 1) and L9.boot_diff(np.ones(5), np.ones(5), 100, 0) == [0.0, 0.0, 0.0]
    tr, ho = L9.holdout_split(1000, 3)
    assert len(ho) == 150 and len(tr) == 850 and not set(tr) & set(ho) and np.array_equal(ho, L9.holdout_split(1000, 3)[1]) and not np.array_equal(ho, L9.holdout_split(1000, 4)[1])


def test_set_comparator_is_equivariant():
    with tempfile.TemporaryDirectory() as tmp:
        sp = L9.Split(L9.load_cache(write_synth(tmp, dict(val=(40, 12))), 'val'))
    torch.manual_seed(0)
    model = L9.SetComparator(sp.d).eval()
    bt = sp.batch(np.arange(40), model.fams, model.h_fams)
    B, N, K = bt['B'], bt['N'], bt['K']
    with torch.no_grad():
        base = model(bt)['score']
        perm = torch.tensor([2, 0, 3, 1])                                       # new agent slot j holds the old agent perm[j]
        inv = torch.argsort(perm)
        b2 = dict(bt, s={'u': bt['s']['u'][:, perm]}, p_d=bt['p_d'][:, perm])
        b_i, c_i = bt['u_dst'] // K // N, bt['u_dst'] % K
        b2['u_dst'] = (b_i * N + inv[(bt['u_dst'] // K) % N]) * K + c_i
        assert (model(b2)['score'] - base).abs().max() < 1e-5                   # permuting the agents changes nothing
    assert base.shape == (B, K) and float(base[~bt['cmask']].abs().sum()) == 0.0 and float(base[bt['cmask']].std()) > 0
    out = model.train()(bt)
    loss = L9.listwise_loss(out['logits'], bt['labels'], bt['cmask'])[0]
    loss.backward()
    assert all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in model.parameters())
    assert sum(p.numel() for p in L9.SetComparator(2048).parameters()) < 400000


def test_model_paths():
    with tempfile.TemporaryDirectory() as tmp:
        sp = L9.Split(L9.load_cache(write_synth(tmp, dict(val=(80, 13))), 'val'))
    torch.manual_seed(1)
    full = sp.batch(np.arange(80), L9.FAMILIES, L9.FAMILIES)
    ones = sp.batch(np.flatnonzero(sp.K == 1), L9.FAMILIES, L9.FAMILIES)       # single-candidate questions only: a batch without any pair
    assert ones['Q'] == 0 and ones['K'] == 1 and ones['p_d'].shape == (ones['B'], 4, 0, 2) and ones['h']['p'].shape == (0, 2, 16) and ones['pa'].shape == (ones['B'], 0)
    ref = L9.FGHeads(sp.d, L9.FAMILIES).eval()(full)
    assert ref['score'].shape == (80, full['K']) and ref['var'].shape == (80, full['K']) and float(ref['reg']) == 0.0 and ref['logp'] == {}
    for het, mh in ((False, False), (True, False), (True, True)):
        model = L9.FGHeads(sp.d, L9.FAMILIES, het=het, mean_head=mh)
        assert model.h_fams == (L9.FAMILIES if het else ()) and torch.allclose(model.eval()(full)['score'], ref['score'], atol=1e-6)      # zero-initialised heads change nothing
        for head in list(model.prec.values() if het else []) + list(model.corr.values() if mh else []):
            torch.nn.init.normal_(head[-1].weight, std=0.3)
            torch.nn.init.normal_(head[-1].bias, std=0.3)
        out = model.train()(full)
        (L9.listwise_loss(out['logits'], full['labels'], full['cmask'])[0] + 0.01 * out['reg']).backward()
        assert all(q.grad is not None and bool(torch.isfinite(q.grad).all()) and float(q.grad.abs().sum()) > 0 for q in model.parameters())   # the solve passes gradients to every head and scalar
        with torch.no_grad():
            out = model.eval()(full)
            assert (float(out['reg']) > 0) == het and set(out['logp']) == (set(L9.FAMILIES) if het else set())
            if het:
                assert out['logp']['u'].shape == full['u_dst'].shape and out['logp']['p'].shape == full['p_dst'].shape and float((out['score'] - ref['score']).abs().max()) > 1e-3
            # the two presentation orders of a pair are exchangeable: swap the columns, the hidden states and the roles of a and b
            swapped = dict(full, pa=full['pb'], pb=full['pa'], p_d=full['p_d'].flip(-1), h=dict(full['h'], p=full['h']['p'].flip(1)))
            assert (model(swapped)['score'] - out['score']).abs().max() < 1e-5
            if mh:                                                              # a correction common to both orders cancels in d = (col0 - col1) / 2
                model.corr['p'][-1].bias += 3.0
                assert (model(full)['score'] - out['score']).abs().max() < 1e-5
            o1 = model(ones)
            assert o1['score'].shape == (ones['B'], 1) and bool(torch.isfinite(o1['score']).all()) and bool(torch.isfinite(o1['var']).all())
    with torch.no_grad():
        o1 = L9.SetComparator(sp.d).eval()(ones)
        assert o1['score'].shape == (ones['B'], 1) and bool(torch.isfinite(o1['score']).all())
    # a split where no question has a pair: the comparator controls are reported as absent
    with tempfile.TemporaryDirectory() as tmp:
        m, r, a = L9.synth_split(30, d=8, seed=14, families=('u', 'p'), k_probs=(1.0,))
        assert a['p_d'].shape == (0, 2) and a['p_h'].shape == (0, 2, 8)
        L9.write_cache(tmp, 'val', m, r, a)
        sp1 = L9.Split(L9.load_cache(tmp, 'val'))
    ctl, _, base = L9.controls(sp1, n_boot=20)
    assert (sp1.Kg, sp1.Qg) == (1, 0) and ctl['copeland'] is None and ctl['comparator'] is None and ctl['unary']['n_eff'] is None and ctl['sum']['pair_acc'] is None and ctl['sum']['em'] == ctl['pool_ceiling']
    pr = L9.predict(L9.FGHeads(8, ('u', 'p'), het=True), sp1)
    assert pr['score'].shape == (30, 1) and np.isfinite(pr['score']).all() and set(pr['logp']) == {'u'}


# ---------------------------------------------------------------- 6. learned precisions on the synthetic problem
def test_synthetic_het_beats_sum():
    with tempfile.TemporaryDirectory() as tmp:
        write_synth(tmp, dict(heads=(3000, 21), val=(2000, 22)), d=32, families=('u',))
        tr, va = L9.Split(L9.load_cache(tmp, 'heads')), L9.Split(L9.load_cache(tmp, 'val'))
    tr_idx, ho_idx = L9.holdout_split(tr.n, 5)
    torch.manual_seed(5)
    model, why = L9.build_model('FG-U-het', tr.d, ['u'])
    assert why is None and model.het and model.fams == ('u',) and L9.build_model('FG-UP-het', tr.d, ['u']) == (None, "families ['p'] are not in the cache")
    rec = L9.train_arm(model, tr, tr_idx, ho_idx, dict(seed=5))
    assert rec['epochs_run'] >= 1 and rec['best_epoch'] >= 1 and rec['curve'][rec['best_epoch']][2] < rec['curve'][0][2] and rec['n_train'] == 2550 and rec['n_holdout'] == 450
    pred = L9.predict(model, va)
    het_m, het_ok = L9.sel_metrics(L9.pick_first(pred['score']), va)
    sum_m, sum_ok = L9.sel_metrics(L9.pick_first(L9.masked(va.dense('u').sum(1), va.cm)), va)
    diag = L9.precision_diag(pred['logp'], va)['u']
    print('synthetic: SUM', sum_m, 'FG-U-het', het_m, 'diag', diag, 'train', {k: v for k, v in rec.items() if k != 'curve'})
    assert het_m['em'] - sum_m['em'] >= 3.0                                     # held-out questions, never seen by the heads
    assert diag['auroc_informed'] > 0.85 and diag['mean_logprec_informed'] > diag['mean_logprec_uninformed'] + 1.0
    assert L9.pair_accuracy(pred['score'], va)['pair_acc'] > L9.pair_accuracy(L9.masked(va.dense('u').sum(1), va.cm), va)['pair_acc'] + 0.03
    assert L9.boot_diff(het_ok, sum_ok, 500, 0)[1] > 0.0
    chk = L9.gbp_check(model, va, n=200)                                        # the real GBP loop with the trained precisions
    assert chk['n'] == 200 and chk['converged'] == 1.0 and chk['max_abs_dev'] < 1e-4 and chk['iters_max'] < 5000


# ---------------------------------------------------------------- 7. the CLI
def test_cli_end_to_end():
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1')
    with tempfile.TemporaryDirectory() as tmp:
        ext, out = os.path.join(tmp, 'ext'), os.path.join(tmp, 'out')
        write_synth(ext, dict(heads=(400, 31), val=(150, 32), fresh=(150, 33)), d=16, families=('u', 'p'))          # no second unary evaluator in this cache
        cmd = [sys.executable, '-B', RUNNER, '--ext', ext, '--train-split', 'heads', '--eval-splits', 'val,fresh', '--out', out, '--seed', '342101', '--epochs', '3', '--device', 'cpu', '--n-boot', '200']
        r = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=600)
        assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
        assert sorted(os.listdir(out)) == ['log.txt', 'picks.json', 'results.json']
        res, picks = json.load(open(os.path.join(out, 'results.json'))), json.load(open(os.path.join(out, 'picks.json')))
        assert res['prereg'] == 'D8-99' and res['complete'] and res['seed'] == 342101 and res['config']['families'] == ['u', 'p'] and res['config']['device'] == 'cpu'
        assert res['config']['n_train'] == 340 and res['config']['n_holdout'] == 60 and res['config']['epochs'] == 3 and len(res['config']['script_sha256']) == 64
        assert sorted(res['skipped']) == ['FG-U2-hom', 'FG-U2P-het'] and all('u2' in v for v in res['skipped'].values())      # arms with a missing family: skipped with a note
        assert sorted(res['arms']) == sorted(['SUM', 'FG-U-hom', 'FG-U-het', 'FG-UP-hom', 'FG-UP-het', 'SET'])
        for arm, a in res['arms'].items():
            assert set(a['splits']) == {'val', 'fresh'} and a['pooled']['n'] == 300
            for s in ('val', 'fresh'):
                m = a['splits'][s]
                assert m['n'] == 150 and 0 <= m['em'] <= 100 and 0 <= m['cond_sel'] <= 1 and 0 <= m['pair_acc'] <= 1 and len(m['diff_vs_sum']) == 3 and m['diff_vs_sum'][1] <= m['diff_vs_sum'][0] <= m['diff_vs_sum'][2]
                assert len(picks['splits'][s]['arms'][arm]) == 150 and len(picks['splits'][s]['ids']) == 150
                assert abs(100 * np.mean(picks['splits'][s]['ok'][arm]) - m['em']) < 1e-3
            if arm == 'SUM':
                assert a['train'] is None and a['pooled']['diff_vs_sum'] == [0.0, 0.0, 0.0]
            else:
                assert 0 <= a['train']['best_epoch'] <= a['train']['epochs_run'] <= 3 and len(a['train']['curve']) == a['train']['epochs_run'] + 1 and a['train']['n_params'] > 0
        assert res['arms']['FG-U-hom']['train']['n_params'] == 3 and set(res['arms']['FG-UP-hom']['train']['scalars']) == {'g_u', 'g_p', 'log_kappa', 'log_alpha'}
        assert res['arms']['FG-U-hom']['splits']['val']['em'] == res['arms']['SUM']['splits']['val']['em']      # equal precisions, full scoring: the same picks as the sum
        assert res['arms']['SET']['families'] == ['u', 'p'] and res['arms']['FG-UP-het']['het'] and not res['arms']['FG-UP-hom']['het']
        dg = res['arms']['FG-UP-het']['diagnostics']['val']
        assert set(dg) == {'u', 'p'} and all(k in dg['u'] for k in ('mean_logprec_informed', 'mean_logprec_uninformed', 'auroc_informed', 'n_contrib_median')) and 0 <= dg['p']['auroc_informed'] <= 1
        ctl = res['controls']['val']
        assert ctl['sum']['em'] == res['arms']['SUM']['splits']['val']['em'] and ctl['pool_ceiling'] >= ctl['oracle_informed']['em'] >= 0 and len(ctl['best_single']['em_agents']) == 4
        assert ctl['best_single']['em_max'] >= ctl['best_single']['em_mean'] and all(ctl[k]['em'] is not None for k in ('copeland', 'bradley_terry', 'copeland_u'))
        assert 1.0 <= ctl['unary']['n_eff'] <= 4.0 and 0 <= ctl['comparator']['order_inconsistent']['all'] <= 1 and ctl['comparator']['pair_acc_agent']['informed'] > ctl['comparator']['pair_acc_agent']['uninformed']
        g = res['gbp_check']
        assert g['arm'] == 'FG-UP-het' and set(g['splits']) == {'val', 'fresh'} and g['splits']['val']['n'] == 150 and g['splits']['val']['max_abs_dev'] < 1e-4 and g['splits']['val']['converged'] == 1.0
        log = open(os.path.join(out, 'log.txt'), encoding='utf-8').read().splitlines()
        assert all(len(ln) > 21 and ln[4] == '-' and ln[10] == 'T' and ln[19] == 'Z' for ln in log) and 'l9_heads done' in log[-1] and any('skipped' in ln and 'FG-U2-hom' in ln for ln in log)
        assert all(ln in r.stdout for ln in log[:3])
        # never overwrite: a second run into the same directory refuses and leaves the files alone
        before = {f: open(os.path.join(out, f), 'rb').read() for f in os.listdir(out)}
        r2 = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=600)
        assert r2.returncode != 0 and 'never overwrite' in r2.stderr
        assert {f: open(os.path.join(out, f), 'rb').read() for f in os.listdir(out)} == before
        # in process: a cache with the verifier only (every arm with u2 or p is skipped, SET runs on u), --arms, --no-none, --mean-head; and the refusals
        ext2, out2 = os.path.join(tmp, 'ext2'), os.path.join(tmp, 'out2')
        write_synth(ext2, dict(heads=(300, 41), val=(120, 42)), d=16, families=('u',))
        base = ['--ext', ext2, '--eval-splits', 'val', '--seed', '7', '--epochs', '2', '--device', 'cpu', '--n-boot', '100']
        assert L9.main(base + ['--out', out2, '--no-none', '--mean-head']) == 0
        res2 = json.load(open(os.path.join(out2, 'results.json')))
        assert sorted(res2['skipped']) == ['FG-U2-hom', 'FG-U2P-het', 'FG-UP-het', 'FG-UP-hom'] and sorted(res2['arms']) == ['FG-U-het', 'FG-U-hom', 'SET', 'SUM']
        assert res2['arms']['SET']['families'] == ['u'] and res2['arms']['FG-U-het']['mean_head'] and not res2['arms']['FG-U-hom']['mean_head'] and res2['config']['no_none']
        assert res2['controls']['val']['copeland'] is None and res2['controls']['val']['bradley_terry'] is None and res2['gbp_check']['arm'] == 'FG-U-het'
        with pytest.raises(SystemExit, match='never overwrite'):
            L9.main(base + ['--out', out2])
        out3 = os.path.join(tmp, 'out3')
        assert L9.main(base + ['--out', out3, '--arms', 'fg-u-hom,SUM']) == 0
        res3 = json.load(open(os.path.join(out3, 'results.json')))
        assert sorted(res3['arms']) == ['FG-U-hom', 'SUM'] and res3['gbp_check'] is None and res3['skipped'] == {}
        with pytest.raises(SystemExit, match='unknown arms'):
            L9.main(base + ['--out', os.path.join(tmp, 'out4'), '--arms', 'SUM,FG-X'])
        with pytest.raises(SystemExit, match='training split'):
            L9.main(['--ext', ext2, '--eval-splits', 'val,heads', '--seed', '7', '--out', os.path.join(tmp, 'out5')])
        assert not os.path.exists(os.path.join(tmp, 'out4')) and not os.path.exists(os.path.join(tmp, 'out5'))
