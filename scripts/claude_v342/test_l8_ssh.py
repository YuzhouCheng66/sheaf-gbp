"""test_l8_ssh.py (Claude, 2026-12-03): CPU tests of SSH (D8-98 appendix 31), the supporting-sentence scoring head.
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -B -m pytest scripts/claude_v342/test_l8_ssh.py -q -p no:cacheprovider"""
import copy
import json
import os
import re
import shutil
import sys
import tempfile

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import pytest  # noqa: E402
import l1_data as D  # noqa: E402
import l7_nagents as L7  # noqa: E402
import l8_bsp as BS  # noqa: E402
import l8_ptr as PT  # noqa: E402
import l8_ssh as SS  # noqa: E402
import test_l7_nagents as T7  # noqa: E402
import test_l8_bsp as TB  # noqa: E402

L7RUNNER = os.path.join(HERE, 'l7_nagents.py')
PTR_LAYER = '0'                                                              # the tiny models have two layers


class FakeAg:
    """a tokenizer for the helpers that only count the tokens of text prefixes: words and newlines"""
    bos = None

    def ids(self, text):
        return re.findall(r'\n|[^\s]+', text)


def zrow():
    return dict(TB.sup_row(), question='who died ?', answer='x')


def true_paragraphs(ex, i):
    return [p for p, (_t, ss) in enumerate(ex['shards'][i]) for s in ss if str(s).strip()]


def spans_of(ag, ex, i):
    doc_t, _ = L7.doc_parts(ex, i)
    return PT.sentence_spans(ag, ex, i, len(ag.ids(doc_t)))


def test_span_paragraphs(monkeypatch):
    ag = FakeAg()
    for N in (2, 4):
        for r in T7.rows_for(6, N):
            for i in range(N):
                sp = spans_of(ag, r, i)
                assert sp is not None and [t for _a, _b, t in sp] == [str(s) for _t, ss in r['shards'][i] for s in ss if str(s).strip()]
                assert SS.span_paragraphs(ag, r, i, sp) == true_paragraphs(r, i)
    z = zrow()                                                         # 'He died in 2005.' is in two paragraphs of shard 0
    sp = spans_of(ag, z, 0)
    assert SS.span_paragraphs(ag, z, 0, sp) == [0, 0, 0, 1, 1] and SS.span_paragraphs(ag, z, 1, spans_of(ag, z, 1)) == [0, 0]
    # a span before the end of the first title line belongs to no paragraph
    assert SS.span_paragraphs(ag, z, 0, [(0, 1, 'x')] + sp) == [-1, 0, 0, 0, 1, 1]
    NL = chr(10)
    first = len(ag.ids('Documents:' + NL + 'Title: ' + z['shards'][0][0][0] + NL))
    assert sp[0][0] == first and SS.span_paragraphs(ag, z, 0, [(first - 1, first, 'x'), (first, first + 1, 'y')]) == [-1, 0]
    # a title line that is not in the prompt: no paragraph can be named
    real = L7.doc_parts
    monkeypatch.setattr(L7, 'doc_parts', lambda ex, i: (real(ex, i)[0].replace('Title: Other' + NL, 'Title: Another' + NL), real(ex, i)[1]))
    assert SS.span_paragraphs(ag, z, 0, sp) == [-1] * len(sp) and SS.span_paragraphs(ag, z, 1, spans_of(ag, z, 1)) == [0, 0]


def test_sentence_labels():
    ag = FakeAg()
    z = zrow()
    sp = spans_of(ag, z, 0)
    para = SS.span_paragraphs(ag, z, 0, sp)
    lab, n_sup, complete = SS.sentence_labels(z, 0, sp, para)
    assert lab == [True, False, True, False, False] and n_sup == 2 and complete     # the same sentence in the paragraph that is not gold: not a label
    lab, n_sup, complete = SS.sentence_labels(z, 1, spans_of(ag, z, 1), [0, 0])
    assert lab == [True, False] and n_sup == 1 and complete
    # a supporting sentence without a span: the set cannot be exact
    lab, n_sup, complete = SS.sentence_labels(z, 0, sp[1:], para[1:])
    assert lab == [False, True, False, False] and n_sup == 2 and not complete
    # a paragraph that could not be named gives no label
    lab, _n, complete = SS.sentence_labels(z, 0, sp, [-1] * len(sp))
    assert lab == [False] * 5 and not complete
    # a blank supporting sentence is not counted; a repeated supporting sentence needs two spans
    two = dict(z, sup=[z['sup'][0] + ['  '], z['sup'][1]])
    assert SS.sentence_labels(two, 0, sp, para) == ([True, False, True, False, False], 2, True)
    rep = dict(z, sup=[[z['sup'][0][0], z['sup'][0][0]], z['sup'][1]])
    assert SS.sentence_labels(rep, 0, sp, para) == ([True, False, False, False, False], 2, False)
    # the gold paragraph holds the same sentence twice and it is a supporting sentence once: the first occurrence is the label
    twice = [sp[0], (sp[1][0], sp[1][1], sp[0][2])] + sp[2:]
    assert SS.sentence_labels(z, 0, twice, para) == ([True, False, True, False, False], 2, True)
    # shards without a gold paragraph
    for r in T7.rows_for(4, 4):
        for i in range(4):
            sp_i = spans_of(ag, r, i)
            lab, n_sup, complete = SS.sentence_labels(r, i, sp_i, SS.span_paragraphs(ag, r, i, sp_i))
            if i in r['gold_shards']:
                assert [t for (_a, _b, t), v in zip(sp_i, lab) if v] == [str(s) for s in r['sup'][i]] and n_sup == len(r['sup'][i]) and complete
            else:
                assert lab == [False] * len(sp_i) and n_sup == 0 and complete
    # a sentence that the shortening cut: the beginning (at least half) of a supporting sentence counts, only when the prompt was shortened
    s0 = z['sup'][0][0]
    cut = [(sp[0][0], sp[0][1], s0[:len(s0) // 2 + 4])] + sp[1:]
    assert SS.sentence_labels(z, 0, cut, para, shortened=True)[0] == [True, False, True, False, False]
    assert SS.sentence_labels(z, 0, cut, para, shortened=False) == ([False, False, True, False, False], 2, False)
    short = [(sp[0][0], sp[0][1], s0[:8])] + sp[1:]
    assert SS.sentence_labels(z, 0, short, para, shortened=True)[0] == [False, False, True, False, False]
    eight = dict(z, sup=[['abcdefgh'], z['sup'][1]])                           # exactly half counts, less than half does not
    assert SS.sentence_labels(eight, 0, [(sp[0][0], sp[0][1], 'abcd')] + sp[1:], para, shortened=True) == ([True, False, False, False, False], 1, True)
    assert SS.sentence_labels(eight, 0, [(sp[0][0], sp[0][1], 'abc')] + sp[1:], para, shortened=True) == ([False] * 5, 1, False)


def test_build_x_and_head_prob():
    rng = np.random.default_rng(0)
    mass = rng.random((5, 6)).astype(np.float32)
    X = SS.build_x(mass, -0.7, [3, 1, 8, 2, 0])
    assert X.shape == (5, 6 + SS.N_EXTRA) and X.dtype == np.float64
    assert np.allclose(X[:, :6], np.log(mass.astype(np.float64) + 1e-4)) and np.allclose(X[:, 6], -0.7) and np.allclose(X[:, 7], np.log([3, 1, 8, 2, 1]))
    assert SS.EPS == 1e-4 and np.isfinite(SS.build_x(np.zeros((2, 6)), -1.0, [1, 1])).all()
    X2 = SS.build_x(mass, [-0.1, -0.2, -0.3, -0.4, -0.5], [1] * 5)
    assert np.allclose(X2[:, 6], [-0.1, -0.2, -0.3, -0.4, -0.5])
    mu, sd, w, b = rng.normal(size=8), rng.random(8) + 0.5, rng.normal(size=8), 0.3
    lin = dict(kind='lin', mu=mu, sd=sd, w=w, b=b)
    assert np.allclose(SS.head_prob(lin, X), 1 / (1 + np.exp(-(((X - mu) / sd) @ w + b))))
    W1, b1, w2, b2 = rng.normal(size=(8, 4)), rng.normal(size=4), rng.normal(size=4), -0.2
    mlp = dict(kind='mlp', mu=mu, sd=sd, W1=W1, b1=b1, w2=w2, b2=b2)
    assert np.allclose(SS.head_prob(mlp, X), 1 / (1 + np.exp(-(np.maximum(0, ((X - mu) / sd) @ W1 + b1) @ w2 + b2))))
    assert SS.head_prob(lin, np.zeros((0, 8))).shape == (0,)
    with pytest.raises(ValueError):
        SS.head_prob(dict(lin, kind='tree'), X)


def test_choose_and_top_m():
    p = np.array([0.2, 0.9, 0.5, 0.9, 0.7])
    assert SS.choose(p, 0.5) == [1, 3, 4] and SS.choose(p, 0.5, max_sent=2) == [1, 3] and SS.choose(p, 0.95) == [] and SS.choose(p, 0.9) == [1, 3]
    assert SS.choose(p, 0.0) == [1, 3, 4] and SS.MAX_SENT == 3                   # five pass, the three largest are sent, in document order
    assert SS.choose(np.array([0.6, 0.6, 0.6, 0.6]), 0.6) == [0, 1, 2]           # ties to the earlier sentence
    assert SS.choose(np.array([0.1, 0.8, 0.7, 0.9, 0.75]), 0.7) == [1, 3, 4]     # the smallest of the four that pass is dropped
    assert SS.choose(np.zeros(0), 0.5) == [] and SS.choose(p, float('inf')) == []
    assert SS.top_m([0.1, 0.5, 0.5, 0.3], 2) == [1, 2] and SS.top_m([0.1, 0.5, 0.5, 0.3], 1) == [1] and SS.top_m([0.4], 2) == [0] and SS.top_m([0.1, 0.3, 0.2], 2) == [1, 2]


def brute_theta(p, y):
    best = None
    for t in sorted(set(p.tolist())):
        pred = p >= t
        tp = int((pred & y).sum())
        f1 = 2 * tp / (int(pred.sum()) + int(y.sum()))
        if best is None or f1 > best[1] + 1e-12 or (abs(f1 - best[1]) <= 1e-12 and t > best[0]):
            best = (t, f1)
    return best


def test_fit_theta_and_ap():
    rng = np.random.default_rng(1)
    for _ in range(200):
        n = int(rng.integers(2, 30))
        p = np.round(rng.random(n), 1)                                       # many ties
        y = rng.random(n) < 0.4
        if not y.any():
            assert SS.fit_theta(p, y) == (float('inf'), 0.0) and SS.avg_precision(p, y) is None
            continue
        th, f1 = SS.fit_theta(p, y)
        bt, bf = brute_theta(p, y)
        assert th == bt and abs(f1 - bf) < 1e-12
    assert SS.fit_theta(np.array([0.9, 0.8, 0.3]), np.array([True, True, False])) == (0.8, 1.0)
    assert SS.fit_theta(np.array([0.9, 0.8, 0.3, 0.2]), np.array([True, False, False, True]))[0] == 0.9      # F1 2/3 at 0.9 and at 0.2: the larger threshold
    assert SS.fit_theta(np.zeros(0), np.zeros(0, bool)) == (float('inf'), 0.0)
    # average precision: no ties -> the mean of the precision at every positive
    for _ in range(50):
        n = int(rng.integers(2, 30))
        p = rng.permutation(n).astype(float)
        y = rng.random(n) < 0.4
        if not y.any():
            continue
        order = np.argsort(-p)
        ys = y[order]
        want = float(np.mean([ys[:k + 1].mean() for k in range(n) if ys[k]]))
        assert abs(SS.avg_precision(p, y) - want) < 1e-12
    assert SS.avg_precision(np.array([3.0, 2.0, 1.0]), np.array([True, False, False])) == 1.0
    assert abs(SS.avg_precision(np.array([1.0, 1.0, 1.0, 1.0]), np.array([True, False, False, False])) - 0.25) < 1e-12   # all tied: the base rate
    assert SS.avg_precision(np.array([1.0, 2.0, 3.0]), np.array([True, False, False])) == pytest.approx(1 / 3)


def slot(label, informed, ok=True, complete=True, mass=None, none_logp=-1.0):
    n = len(label)
    return dict(q=0, agent=0, ok=ok, informed=informed, complete=complete, shortened=False, none_logp=none_logp, argmax_none=False, n_sup=sum(label), label=list(label),
                mass=(np.zeros((n, 4), np.float32) if mass is None else np.asarray(mass, np.float32)), ntok=[5] * n, para=[0] * n)


def test_rule_readout():
    slots = [slot([True, False, False], True), slot([False, False], False), slot([True, True, False], True), slot([False, False], False), slot([True, False], True, complete=False),
             slot([], True, ok=False)]
    r = SS.rule_readout(slots, [[0], [], [0, 1], [1], [0], None])
    assert r['n'] == 6 and r['no_spans'] == 1 and r['incomplete'] == 1 and r['informed_slots'] == 4
    assert r['exact_all'] == pytest.approx(300 / 6) and r['exact_informed'] == pytest.approx(50.0) and r['exact_uninformed'] == pytest.approx(50.0)
    assert r['precision'] == pytest.approx(4 / 5) and r['recall'] == 1.0 and r['f1'] == pytest.approx(8 / 9)
    assert r['sent_mean'] == pytest.approx(1.0) and r['silent_given_informed'] == 0.0 and r['silent_given_uninformed'] == 50.0
    assert r['n_sent_hist'] == {'0': 1, '1': 3, '2': 1, '3': 0}
    r = SS.rule_readout(slots, [[1], [], [0], [], [0], None])                   # a wrong sentence; one of two
    assert r['exact_all'] == pytest.approx(200 / 6) and r['exact_informed'] == 0.0 and r['exact_uninformed'] == 100.0
    assert r['precision'] == pytest.approx(2 / 3) and r['recall'] == pytest.approx(2 / 4)
    r = SS.rule_readout(slots[:2], [[], []])                                    # nothing sent
    assert r['exact_informed'] == 0.0 and r['exact_uninformed'] == 100.0 and r['precision'] is None and r['recall'] == 0.0 and r['silent_given_informed'] == 100.0
    r = SS.rule_readout(slots[:1], [[0, 2]])                                    # a superset is not exact
    assert r['exact_all'] == 0.0 and r['precision'] == 0.5 and r['recall'] == 1.0
    # a slot without spans, or with a supporting sentence that has no span, is exact for no rule, also when its shard is not a holder
    r = SS.rule_readout([slot([], False, ok=False), slot([False], False, complete=False), slot([False], False)], [None, [], []])
    assert r['exact_all'] == pytest.approx(100 / 3) and r['exact_uninformed'] == pytest.approx(100 / 3) and r['no_spans'] == 1 and r['incomplete'] == 1


def test_rule_choice():
    H = 2
    mass = np.zeros((4, 3 * H), np.float32)                                  # 3 layers of 2 heads
    mass[:, 1 * H:2 * H] = [[0.125, 0.125], [0.5, 0.25], [0.0625, 0.0625], [0.375, 0.375]]     # layer 1: scores 0.125, 0.375, 0.0625, 0.375
    mass[:, 2 * H:3 * H] = [[0.9, 0.9], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]]       # another layer says sentence 0
    s = slot([False, True, False, False], True, mass=mass, none_logp=-0.4)
    assert np.array_equal(SS.layer_score(mass, 1, H), [0.125, 0.375, 0.0625, 0.375]) and np.allclose(SS.layer_score(mass, 2, H), [0.9, 0, 0, 0])
    assert SS.rule_choice(s, 'top1', layer=1, n_heads=H) == [1] and SS.rule_choice(s, 'top2', layer=1, n_heads=H) == [1, 3] and SS.rule_choice(s, 'top1', layer=2, n_heads=H) == [0]
    assert SS.rule_choice(s, 'top2g', layer=1, n_heads=H, tau=-0.5) == [] and SS.rule_choice(s, 'top2g', layer=1, n_heads=H, tau=-0.3) == [1, 3]
    assert SS.rule_choice(s, 'top2g', layer=1, n_heads=H, tau=-0.4) == [1, 3]      # silent only when log p(none) > tau
    F = 3 * H + SS.N_EXTRA
    w = np.zeros(F)
    w[2 * H] = 1.0                                                           # the head reads layer 2, head 0
    head = dict(kind='lin', mu=np.zeros(F), sd=np.ones(F), w=w, b=0.0)
    p = SS.head_prob(head, SS.build_x(mass, s['none_logp'], s['ntok']))
    assert SS.rule_choice(s, 'ssh', head=head, theta=float(p[0])) == [0] and SS.rule_choice(s, 'ssh', head=head, theta=float(p[1])) == [0, 1, 2]
    with pytest.raises(ValueError):
        SS.rule_choice(s, 'other', layer=1, n_heads=H)
    out = SS.all_rules([s], head, float(p[0]), 1, H, -0.5)
    assert set(out) == set(SS.RULES) and out['ssh']['exact_all'] == 0.0 and out['top1']['exact_all'] == 100.0 and out['top2']['exact_all'] == 0.0 and out['top2g']['silent_given_informed'] == 100.0
    w2 = np.zeros(F)
    w2[F - 2] = 1.0                                                          # the head reads log p(none): the same for all sentences of a slot
    head2 = dict(kind='lin', mu=np.zeros(F), sd=np.ones(F), w=w2, b=0.0)
    assert np.allclose(SS.head_prob(head2, SS.build_x(mass, -0.4, s['ntok'])), 1 / (1 + np.exp(0.4)))
    assert SS.rule_choice(s, 'ssh', head=head2, theta=0.45) == [] and SS.rule_choice(s, 'ssh', head=head2, theta=0.40) == [0, 1, 2]     # p = 0.401: the slot's log p(none) is a feature
    w3 = np.zeros(F)
    w3[F - 1] = 1.0                                                          # the head reads the length of the sentence: p = n / (1 + n)
    head3 = dict(kind='lin', mu=np.zeros(F), sd=np.ones(F), w=w3, b=0.0)
    assert SS.rule_choice(dict(s, ntok=[1, 99, 1, 1]), 'ssh', head=head3, theta=0.9) == [1] and SS.rule_choice(dict(s, ntok=[1, 1, 1, 1]), 'ssh', head=head3, theta=0.9) == []
    assert SS.rule_readout([s, slot([False], False, ok=False)], [[1], None])['no_spans'] == 1 and SS.rule_readout([s, slot([False], False, ok=False, complete=False)], [[1], None])['incomplete'] == 0


def test_pack_unpack_and_split():
    rng = np.random.default_rng(2)
    slots = []
    for q in range(5):
        for a in range(4):
            n = int(rng.integers(1, 6))
            ok = not (q == 2 and a == 1)
            slots.append(dict(q=q, agent=a, ok=ok, informed=bool(a < 2), complete=bool(ok and a != 3), shortened=bool(q == 4), none_logp=float(-rng.random()), argmax_none=bool(a % 2),
                              n_sup=int(a < 2), mass=(rng.random((n, 6)).astype(np.float32) if ok else None), ntok=([int(x) for x in rng.integers(1, 9, n)] if ok else []),
                              label=([bool(x) for x in rng.random(n) < 0.3] if ok else []), para=([int(x) for x in rng.integers(-1, 3, n)] if ok else [])))
    with tempfile.TemporaryDirectory() as td:
        fp = os.path.join(td, 'f.npz')
        np.savez(fp, **SS.pack(slots, [f'q{k}' for k in range(5)]))
        with np.load(fp, allow_pickle=False) as zf:
            z = {k: zf[k] for k in zf.files}
        back = SS.unpack(z)
        assert int(z['n_questions']) == 5 and len(back) == len(slots)
        for a, b in zip(slots, back):
            for k in ('q', 'agent', 'ok', 'informed', 'complete', 'shortened', 'argmax_none', 'n_sup', 'ntok', 'label', 'para'):
                assert a[k] == b[k], k
            assert abs(a['none_logp'] - b['none_logp']) < 1e-12
            assert (b['mass'].shape == (0, 6)) if not a['ok'] else np.array_equal(a['mass'], b['mass'])
        bad = dict(SS.pack(slots, ['q'] * 5))
        bad['slot_n'] = bad['slot_n'].copy()
        bad['slot_n'][0] += 1
        with pytest.raises((ValueError, IndexError)):
            SS.unpack(bad)
    assert SS.split_rows(10, 6, 3) == (range(0, 6), range(7, 10)) and SS.split_rows(9, 6, 3) == (range(0, 6), range(6, 9))
    for a in ((10, 8, 3), (10, 0, 3), (10, 3, 0)):
        with pytest.raises(SystemExit):
            SS.split_rows(*a)
    assert SS.ids_sha(['a', 'b']) != SS.ids_sha(['b', 'a']) and SS.ids_sha(['a', 'b']) == SS.ids_sha(('a', 'b')) and len(SS.ids_sha([])) == 64


def test_fit_heads():
    rng = np.random.default_rng(3)
    n, F = 4000, 6
    X = rng.normal(size=(n, F)) * [1, 5, 1, 1, 0.1, 1] + [0, 3, 0, 0, 0, 0]
    y = ((X[:, 0] - (X[:, 1] - 3) / 5 + 0.3 * rng.normal(size=n)) > 0.5)
    h = SS.fit_lin(X, y, l2=1.0)
    assert h['kind'] == 'lin' and np.allclose(h['mu'], X.mean(0)) and np.allclose(h['sd'], X.std(0)) and h['w'].shape == (F,)
    assert h['w'][0] > 1.0 and h['w'][1] < -1.0 and np.abs(h['w'][2:]).max() < 0.5 * min(h['w'][0], -h['w'][1])       # standardised: both directions count alike
    p = SS.head_prob(h, X)
    assert SS.avg_precision(p, y) > 0.95 and abs(p.mean() - y.mean()) < 0.01     # calibrated in the mean (the bias is not penalised)
    h2 = SS.fit_lin(X, y, l2=1.0)
    assert np.array_equal(h['w'], h2['w']) and h['b'] == h2['b']                 # deterministic
    strong = SS.fit_lin(X, y, l2=2000.0)
    assert np.linalg.norm(strong['w']) < 0.5 * np.linalg.norm(h['w']) and abs(SS.head_prob(strong, X).mean() - y.mean()) < 0.01
    const = SS.fit_lin(np.c_[X, np.ones(n)], y)                               # a constant feature does not break the standardisation
    assert np.isfinite(const['w']).all() and const['sd'][-1] == 1e-6
    # the loss is the mean cross-entropy plus l2 / (2 n) |w|^2: a finite-difference check of the optimum
    def loss(w, b, l2=1.0):
        u = ((X - h['mu']) / h['sd']) @ w + b
        return float(np.mean(np.log1p(np.exp(-np.where(y, u, -u)))) + l2 / (2 * n) * (w * w).sum())
    base = loss(h['w'], h['b'])
    assert abs(base - h['train_loss']) < 1e-9
    for k in range(F):
        for d in (-1e-2, 1e-2):
            w = h['w'].copy()
            w[k] += d
            assert loss(w, h['b']) > base - 1e-9
    assert loss(h['w'], h['b'] + 1e-2) > base - 1e-9 and loss(h['w'], h['b'] - 1e-2) > base - 1e-9
    # the mlp: a seeded fit; it learns what a linear head cannot
    yx = (X[:, 0] * X[:, 2] > 0)
    m = SS.fit_mlp(X, yx, seed=7, epochs=30, batch=256)
    m2 = SS.fit_mlp(X, yx, seed=7, epochs=30, batch=256)
    m3 = SS.fit_mlp(X, yx, seed=8, epochs=30, batch=256)
    assert m['kind'] == 'mlp' and m['W1'].shape == (F, SS.MLP_HIDDEN) and np.allclose(m['W1'], m2['W1']) and not np.allclose(m['W1'], m3['W1'])
    ap_m, ap_l = SS.avg_precision(SS.head_prob(m, X), yx), SS.avg_precision(SS.head_prob(SS.fit_lin(X, yx), X), yx)
    assert ap_m > 0.9 and ap_l < 0.65
    with tempfile.TemporaryDirectory() as td:
        for head, th in ((h, 0.37), (m, float('inf'))):
            fp = os.path.join(td, f'{head["kind"]}.npz')
            SS.save_head(fp, head, th, 3, 2)
            back, theta, L, H = SS.load_head(fp)
            assert back['kind'] == head['kind'] and theta == th and (L, H) == (3, 2) and np.allclose(SS.head_prob(back, X[:50]), SS.head_prob(head, X[:50]))


def test_parser_defaults():
    a = SS.build_parser().parse_args(['--job', 'fit'])
    assert (a.ptr_layer, a.sel_layer, a.k_ev, a.max_ctx_tokens, a.select_n, a.fit_n, a.dev_n, a.l2, a.mlp_epochs, a.dev_tol, a.splits) == (16, 18, 32, 900, 150, 3400, 600, 1.0, 20, 1.0, 'val,fresh')
    assert (SS.MAX_SENT, SS.WIN_CAP, SS.MLP_HIDDEN, SS.MLP_MARGIN, SS.GATE_MARGIN, SS.N_EXTRA) == (3, 128, 64, 0.02, 10.0, 2) and SS.RULES == ('ssh', 'top2', 'top2g', 'top1')
    assert SS.pick_kind(0.5, 0.52) == 'mlp' and SS.pick_kind(0.5, 0.519) == 'lin' and SS.pick_kind(0.5, 0.9) == 'mlp' and SS.pick_kind(None, 0.9) == 'lin' and SS.pick_kind(0.5, None) == 'lin'
    with pytest.raises(SystemExit):
        SS.main([])
    with pytest.raises(SystemExit):
        SS.build_parser().parse_args(['--job', 'train'])
    for job in SS.JOBS:
        with pytest.raises(SystemExit):
            SS.main(['--job', job])                                          # required arguments


def test_cli_tiny(monkeypatch):
    N = 4
    feats, pw = [], []
    real_sf, real_pw = SS.sent_features, PT.pointer_windows

    def spy_sf(ag, batch, j, max_ctx, **kw):
        items = real_sf(ag, batch, j, max_ctx, **kw)
        for ex, it in zip(batch, items):
            feats.append((ex['id'], j, max_ctx, it))
        return items

    def spy_pw(ag, exs, j, source, layer, k, max_ctx, **kw):
        wins, nones, info = real_pw(ag, exs, j, source, layer, k, max_ctx, **kw)
        for q, ex in enumerate(exs):
            pw.append((ex['id'], j, source, kw.get('sent_m', 0), layer, k, [int(t) for t in wins[q]], bool(nones[q]), info['texts'][q], info['none_logp'][q]))
        return wins, nones, info

    with tempfile.TemporaryDirectory() as td:
        rows = T7.rows_for(33, N)
        tr, va, fr, hd = rows[:6], rows[6:10], rows[10:13], rows[13:33]
        for tag, rs in (('v', va), ('f', fr), ('h', hd)):
            for r in rs:
                r['id'] += tag
        paths = {}
        for name, rs in (('train', tr), ('val', va), ('fresh', fr), ('heads', hd)):
            paths[name] = os.path.join(td, f'{name}.jsonl')
            D.write_jsonl(paths[name], rs)
        common = ['--n-agents', str(N), '--seed', '5', '--val', paths['val'], '--fresh', paths['fresh'], '--tiny', '--keep-preds', '--allow-fallback-data', '--eval-batch', '2', '--gen-batch', '2',
                  '--score-batch', '4', '--max-ctx-tokens', '400', '--k-ev', '4', '--max-new-tokens', '3', '--sel-layer', '1']
        c7 = common + ['--train', paths['train'], '--warmup', '1', '--log-every', '1', '--budget', '8']
        runs = os.path.join(td, 'runs')
        ts, rc, gn, vr = (os.path.join(runs, f'{k}-N{N}-s5') for k in ('TSEND', 'RECV', 'GEN', 'VER'))
        T7.run([L7RUNNER, '--job', 'tsend', '--out', ts, '--steps', '2', '--batch', '2', '--stage2-examples', '2'] + c7, td)
        T7.run([L7RUNNER, '--job', 'recv', '--out', rc, '--steps', '2', '--batch', '2'] + c7, td)
        T7.run([L7RUNNER, '--job', 'gen', '--out', gn, '--recv-from', rc] + c7, td)
        T7.run([L7RUNNER, '--job', 'ver', '--out', vr, '--recv-from', rc, '--cands-from', os.path.join(gn, 'cands_train.json'), '--steps', '2', '--batch', '2'] + c7, td)
        ck = ['--hf-cache', os.path.join(td, 'no-cache'), '--ptr-layer', PTR_LAYER, '--heads', paths['heads'], '--train', paths['train'], '--select-n', '5']
        ext_args = ['--job', 'ext', '--tsend-from', ts] + ck + common

        def boom(*_a, **_k):
            raise RuntimeError('the model was loaded')
        # ---------------- ext: bad inputs stop before the model is loaded
        bad = copy.deepcopy(hd)
        bad[-1]['sup'][BS.holders(bad[-1])[0]] = []
        D.write_jsonl(os.path.join(td, 'bad.jsonl'), bad)
        D.write_jsonl(os.path.join(td, 'overlap.jsonl'), hd[:-1] + [tr[-1]])
        with monkeypatch.context() as mp:
            mp.setattr(L7, 'build_agent', boom)
            with pytest.raises(ValueError):
                SS.main(['--out', os.path.join(td, 'X1')] + [(os.path.join(td, 'bad.jsonl') if c == paths['heads'] else c) for c in ext_args])
            with pytest.raises(SystemExit):
                SS.main(['--out', os.path.join(td, 'X2')] + [(os.path.join(td, 'overlap.jsonl') if c == paths['heads'] else c) for c in ext_args])
            with pytest.raises(RuntimeError):
                SS.main(['--out', os.path.join(td, 'X3')] + ext_args)
        # ---------------- ext
        monkeypatch.setattr(SS, 'sent_features', spy_sf)
        monkeypatch.setattr(PT, 'pointer_windows', spy_pw)
        fx = os.path.join(td, 'SSHX')
        assert SS.main(['--out', fx] + ext_args) == 0
        sx = json.load(open(os.path.join(fx, 'summary.json')))
        assert sx['job'] == 'ssh-ext' and sx['complete'] and sx['ids'] == [r['id'] for r in hd] and sx['ids_sha'] == SS.ids_sha(sx['ids']) and sx['ptr_layer'] == int(PTR_LAYER)
        assert sx['tsend']['role'] == 'tsend' and set(sx['scripts_sha']) == set(SS.SCRIPTS) and sx['data']['heads']['n'] == 20 and sx['data']['heads']['used'] == 20
        dt = sx['data']['train']
        assert (dt['n'], dt['used'], dt['first_id'], dt['last_id']) == (6, 5, tr[0]['id'], tr[4]['id'])
        gate = [x for x in pw if x[2] == 'ptr' and x[3] == 0]
        assert len(gate) == 5 * N and {x[0] for x in gate} == {r['id'] for r in tr[:5]} and {x[4] for x in gate} == {int(PTR_LAYER)}
        sc = [x[9] for x in gate]
        un = [x[1] not in next(r for r in tr if r['id'] == x[0])['gold_shards'] for x in gate]
        tau_w, acc_w = PT.fit_gate(sc, un)
        assert sx['gate_fit']['tau'] == PT.jnum(tau_w) and sx['gate_fit']['accuracy'] == acc_w and sx['gate_fit']['n_slots'] == 5 * N
        tau = float(sx['gate_fit']['tau'])
        L, H = sx['n_layers'], sx['n_heads']
        assert L == 2 and H >= 1
        z = SS.load_npz(os.path.join(fx, 'feats.npz'))
        slots = SS.unpack(z)
        st = sx['stats']
        assert len(slots) == 20 * N == st['slots'] and st['no_spans'] == 0 and st['incomplete'] == 0 and st['informed'] == 40 and st['unassigned'] == 0 and z['mass'].shape == (st['sentences'], L * H)
        assert sorted((s['q'], s['agent']) for s in slots) == [(q, a) for q in range(20) for a in range(N)]
        ext_items = {(qid, j): it for qid, j, _mc, it in feats}
        assert len(ext_items) == 20 * N and {mc for _q, _j, mc, _it in feats} == {400}
        for s in slots:
            ex = hd[s['q']]
            it = ext_items[(ex['id'], s['agent'])]
            assert np.array_equal(s['mass'], it['mass']) and s['ntok'] == it['ntok'] == [b - a for a, b, _t in it['spans']] and s['none_logp'] == it['none_logp']
            assert s['informed'] == (s['agent'] in ex['gold_shards']) and s['ok'] and s['complete'] and (it['n_layers'], it['n_heads']) == (L, H)
            texts = [t for _a, _b, t in it['spans']]
            assert texts == [str(x) for _t, ss in ex['shards'][s['agent']] for x in ss if str(x).strip()] and s['para'] == true_paragraphs(ex, s['agent'])
            assert [t for t, v in zip(texts, s['label']) if v] == [str(x) for x in ex['sup'][s['agent']]] and s['n_sup'] == len(ex['sup'][s['agent']])
            assert (s['mass'] >= 0).all() and s['mass'].shape == (len(texts), L * H)
        # ---------------- ext on the first three rows only, with a context that cannot hold the longest prompt
        assert st['shortened'] == 0 and not any(s['shortened'] for s in slots)
        ctx3 = max(len(ext_items[(r['id'], j)]['ids']) for r in hd[:3] for j in range(N)) - 5
        fx3 = os.path.join(td, 'SSHX3')
        assert SS.main(['--out', fx3, '--limit-heads', '3'] + [(str(ctx3) if (c == '400' and ext_args[k - 1] == '--max-ctx-tokens') else c) for k, c in enumerate(ext_args)]) == 0
        sx3 = json.load(open(os.path.join(fx3, 'summary.json')))
        slots3 = SS.unpack(SS.load_npz(os.path.join(fx3, 'feats.npz')))
        assert (sx3['data']['heads']['n'], sx3['data']['heads']['used']) == (20, 3) and sx3['ids'] == [r['id'] for r in hd[:3]] and len(slots3) == 3 * N == sx3['stats']['slots']
        long3 = {(q, j) for q in range(3) for j in range(N) if len(ext_items[(hd[q]['id'], j)]['ids']) > ctx3}
        assert long3 and {(s['q'], s['agent']) for s in slots3 if s['shortened']} == long3 and sx3['stats']['shortened'] == len(long3)
        # ---------------- fit
        ff = os.path.join(td, 'SSHF')
        fit_args = ['--job', 'fit', '--seed', '5', '--feats', fx, '--fit-n', '14', '--dev-n', '6', '--mlp-epochs', '3']
        with pytest.raises(SystemExit):
            SS.main(['--out', os.path.join(td, 'F0'), '--job', 'fit', '--seed', '6', '--feats', fx, '--fit-n', '14', '--dev-n', '6'])      # the features of another seed
        with pytest.raises(SystemExit):
            SS.main(['--out', os.path.join(td, 'F1'), '--job', 'fit', '--seed', '5', '--feats', fx, '--fit-n', '15', '--dev-n', '6'])
        fx2 = os.path.join(td, 'SSHX2')                                          # features that changed after the ext job
        shutil.copytree(fx, fx2)
        np.savez(os.path.join(fx2, 'feats.npz'), **SS.pack(slots[::-1], sx['ids']))
        with pytest.raises(SystemExit):
            SS.main(['--out', os.path.join(td, 'F2'), '--job', 'fit', '--seed', '5', '--feats', fx2, '--fit-n', '14', '--dev-n', '6'])
        assert SS.main(['--out', ff] + fit_args) == 0
        sf = json.load(open(os.path.join(ff, 'summary.json')))
        assert sf['job'] == 'ssh-fit' and sf['complete'] and (sf['fit_n'], sf['dev_n'], sf['n_layers'], sf['n_heads'], sf['ptr_layer']) == (14, 6, L, H, int(PTR_LAYER)) and sf['kind'] in ('lin', 'mlp')
        assert sf['fit_ids_sha'] == SS.ids_sha([r['id'] for r in hd[:14]]) and sf['dev_ids_sha'] == SS.ids_sha([r['id'] for r in hd[14:]]) and sf['feats']['sha256'] == sx['feats']['sha256']
        fit_s, dev_s = [s for s in slots if s['q'] < 14], [s for s in slots if s['q'] >= 14]
        Xf, yf = SS.stack_xy(fit_s)
        Xd, yd = SS.stack_xy(dev_s)
        assert sf['sentences'] == dict(fit=len(yf), fit_positive=int(yf.sum()), dev=len(yd), dev_positive=int(yd.sum())) and Xf.shape[1] == L * H + 2
        head, theta, L2, H2 = SS.load_head(os.path.join(ff, 'head.npz'))
        assert (L2, H2) == (L, H) and head['kind'] == sf['kind'] and PT.jnum(theta) == sf['theta'] and sf['tau'] == PT.jnum(tau)
        lin = SS.fit_lin(Xf, yf, l2=1.0)
        assert abs(sf['ap']['lin']['dev'] - SS.avg_precision(SS.head_prob(lin, Xd), yd)) < 1e-9 and abs(sf['ap']['lin']['fit'] - SS.avg_precision(SS.head_prob(lin, Xf), yf)) < 1e-9
        want_kind = 'mlp' if sf['ap']['mlp']['dev'] >= sf['ap']['lin']['dev'] + 0.02 else 'lin'
        assert sf['kind'] == want_kind
        if sf['kind'] == 'lin':
            assert np.allclose(head['w'], lin['w']) and np.allclose(head['mu'], Xf.mean(0))                 # fitted on the first 14 questions only
        th_w, f1_w = SS.fit_theta(SS.head_prob(head, Xd), yd)
        assert theta == th_w and abs(sf['theta_f1'] - f1_w) < 1e-12                                          # theta from the dev questions
        want = SS.all_rules(dev_s, head, theta, int(PTR_LAYER), H, tau)
        assert sf['dev'] == json.loads(json.dumps(want)) and sf['fit'] == json.loads(json.dumps(SS.all_rules(fit_s, head, theta, int(PTR_LAYER), H, tau)))
        assert sf['dev']['ssh']['n'] == 6 * N and sf['dev']['top2']['sent_mean'] == 2.0 and sf['dev']['top1']['sent_mean'] == 1.0
        assert abs(sf['margin_exact_over_top2g'] - (want['ssh']['exact_all'] - want['top2g']['exact_all'])) < 1e-9 and sf['launch_gate'] == (sf['margin_exact_over_top2g'] >= 10.0)
        assert len(sf['layer_ap_dev']) == L and abs(sf['layer_ap_dev'][1] - SS.avg_precision(np.concatenate([SS.layer_score(s['mass'], 1, H) for s in dev_s]), yd)) < 1e-12
        with pytest.raises(SystemExit):
            SS.main(['--out', ff] + fit_args)                                    # never overwrite
        mlp = SS.fit_mlp(Xf, yf, 5, epochs=3)                                    # the other head: the first 14 questions only, the seed of the run
        assert abs(sf['ap']['mlp']['dev'] - SS.avg_precision(SS.head_prob(mlp, Xd), yd)) < 1e-9 and abs(sf['ap']['mlp']['fit'] - SS.avg_precision(SS.head_prob(mlp, Xf), yf)) < 1e-9
        assert not np.allclose(mlp['W1'], SS.fit_mlp(Xf, yf, 0, epochs=3)['W1']) and not np.allclose(mlp['W1'], SS.fit_mlp(Xd, yd, 5, epochs=3)['W1'])
        if sf['kind'] == 'mlp':
            assert np.allclose(head['W1'], mlp['W1']) and np.allclose(head['w2'], mlp['w2'])
        for gm, want_gate, name in ((1e9, False, 'F3'), (-1e9, True, 'F4'), (sf['margin_exact_over_top2g'], True, 'F5')):      # the launch gate: margin >= GATE_MARGIN
            with monkeypatch.context() as mp:
                mp.setattr(SS, 'GATE_MARGIN', gm)
                assert SS.main(['--out', os.path.join(td, name)] + fit_args) == 0
            sg = json.load(open(os.path.join(td, name, 'summary.json')))
            assert sg['launch_gate'] is want_gate and sg['margin_exact_over_top2g'] == sf['margin_exact_over_top2g']
        # ---------------- eval
        ev = ['--job', 'eval', '--tsend-from', ts, '--recv-from', rc, '--verify-from', vr, '--head', ff] + ck + common
        with monkeypatch.context() as mp:
            mp.setattr(L7, 'build_agent', boom)
            with pytest.raises(SystemExit):                                      # heads rows that are not the rows of the fit
                SS.main(['--out', os.path.join(td, 'E1')] + [(os.path.join(td, 'overlap.jsonl') if c == paths['heads'] else c) for c in ev])
            with pytest.raises(SystemExit):                                      # the head of another seed
                SS.main(['--out', os.path.join(td, 'E2')] + [('6' if (c == '5' and ev[k - 1] == '--seed') else c) for k, c in enumerate(ev)])
            D.write_jsonl(os.path.join(td, 'val_overlap.jsonl'), va[:-1] + [hd[0]])
            with pytest.raises(SystemExit):                                      # a VAL file that holds a question of the head
                SS.main(['--out', os.path.join(td, 'E4')] + [(os.path.join(td, 'val_overlap.jsonl') if c == paths['val'] else c) for c in ev])
            with pytest.raises(RuntimeError):
                SS.main(['--out', os.path.join(td, 'E3')] + ev)
        feats.clear()
        pw.clear()
        made = []
        real_P = SS.SshPrompter

        class Spy(real_P):
            def __init__(self, *a, **k):
                super().__init__(*a, **k)
                made.append(self)
                self.sent = []

            def windows(self, batch, i, tag=''):
                out = super().windows(batch, i, tag)
                self.sent.append((tag, i, [ex['id'] for ex in batch], [list(w) for w in out]))
                return out
        monkeypatch.setattr(SS, 'SshPrompter', Spy)
        out = os.path.join(td, 'SSH')
        assert SS.main(['--out', out] + ev) == 0
        s = json.load(open(os.path.join(out, 'summary.json')))
        assert s['job'] == 'ssh' and s['complete'] and s['configs'] == ['ssh'] and s['splits'] == ['val', 'fresh'] and s['head']['sha256'] == sf['head']['sha256'] and s['head']['kind'] == sf['kind']
        assert s['consts'] == dict(max_sent=3, win_cap=128, k_win=64, eps=1e-4) and set(s['data']) == {'val', 'fresh', 'heads'} and set(s['scripts_sha']) == set(SS.SCRIPTS)
        dc = s['dev_check']
        assert dc['ok'] and dc['exact_fit'] == sf['dev']['ssh']['exact_all'] and abs(dc['diff']) < 1e-9 and dc['readout']['n'] == 6 * N           # the same machine: the same features
        assert len(made) == 1 and (made[0].N, made[0].max_ctx, made[0].k_ev, made[0].sel_layer, made[0].ptr_layer, made[0].theta) == (N, 400, 4, 1, int(PTR_LAYER), theta)
        P = made[0]
        dev_feats = [(qid, j) for qid, j, _mc, _it in feats if qid.endswith('h')]
        assert sorted(dev_feats) == sorted((r['id'], j) for r in hd[14:] for j in range(N))          # the dev check used the last 6 questions
        ev_items = {(qid, j): it for qid, j, _mc, it in feats if not qid.endswith('h')}
        by = {r['id']: r for r in va + fr}
        assert {t for t, _i, _ids, _w in P.sent} == {'val/ssh', 'fresh/ssh'}
        n_slots = 0
        for _tag, i, ids, ws in P.sent:
            for qid, w in zip(ids, ws):
                ex, it = by[qid], ev_items[(qid, i)]
                p = SS.head_prob(head, SS.build_x(it['mass'], it['none_logp'], it['ntok']))
                ch = SS.choose(p, theta)
                if ch:
                    picks = [(it['para'][r], it['spans'][r][2]) for r in ch]
                    full = [int(t) for t in P.ag.ids(BS.titled(ex, i, picks))]
                else:
                    full = []
                assert w == full[:128]
                n_slots += 1
        assert n_slots == (len(va) + len(fr)) * N and not [x for x in pw if x[2] != 'ptr']            # the pointer is called by nothing but a fallback
        assert len([1 for qid, _j, _mc, _it in feats if not qid.endswith('h')]) == n_slots            # one sender pass per slot
        for spn, rs in (('val', va), ('fresh', fr)):
            assert list(s[spn]) == ['ssh']
            v = s[spn]['ssh']
            recs = json.load(open(os.path.join(out, f'preds_{spn}_ssh.json')))
            assert [r['id'] for r in recs] == [r['id'] for r in rs] and v['n'] == len(rs) and v['windows']['n'] == N * len(rs) and v['windows']['informed_slots'] == 2 * len(rs)
            assert abs(v['em'] - 100.0 * sum(r['ok']['ver_sum'] for r in recs) / len(recs)) < 1e-9
            n_exact = 0
            for r in recs:
                ex = by[r['id']]
                assert len(r['sent']) == N and [x['informed'] for x in r['sent']] == [i in ex['gold_shards'] for i in range(N)] and r['type'] == ex.get('type')
                for i, x in enumerate(r['sent']):
                    it = ev_items[(r['id'], i)]
                    p = SS.head_prob(head, SS.build_x(it['mass'], it['none_logp'], it['ntok']))
                    ch = SS.choose(p, theta)
                    lab = [t in [str(q) for q in ex['sup'][i]] and true_paragraphs(ex, i)[k] == ([pp[0] for pp in ex['shards'][i]].index(next(g for g, sh in zip(ex['gold_title'], ex['gold_shards']) if sh == i)) if i in ex['gold_shards'] else -9)
                           for k, (_a, _b, t) in enumerate(it['spans'])]
                    assert x['n_sent'] == len(ch) and x['n_pass'] == int((p >= theta).sum()) and x['silent'] == (not ch) and x['form'] == ('titled' if ch else 'none') and (x['n_tok'] == 0) == x['silent']
                    assert x['exact'] == ((not x['capped']) and ch == [k for k, v2 in enumerate(lab) if v2]) and abs(x['p_max'] - float(p.max())) < 1e-12
                    if x['informed']:
                        assert x['sup_n'] == len(ex['sup'][i]) and x['sup_hit'] == (0 if x['capped'] else sum(1 for k in ch if lab[k]))
                    else:
                        assert x['sup_n'] == 0 and x['sup_hit'] == 0
                    n_exact += x['exact']
            w = v['windows']
            assert abs(w['exact_all'] - 100.0 * n_exact / (N * len(rs))) < 1e-9 and sum(w['forms'].values()) == N * len(rs) and w['forms']['fallback'] == 0 and w['forms']['untitled'] == 0
            assert sum(w['n_sent_hist_informed'].values()) == 2 * len(rs) and sum(w['n_sent_hist_uninformed'].values()) == 2 * len(rs)
            assert abs(w['empty_rate'] - np.mean([x['silent'] for r in recs for x in r['sent']])) < 1e-12
        # ---------------- the dev check stops the run when the features differ from the fit
        ff2 = os.path.join(td, 'SSHF2')
        shutil.copytree(ff, ff2)
        s2 = json.load(open(os.path.join(ff2, 'summary.json')))
        s2['dev']['ssh']['exact_all'] = (s2['dev']['ssh']['exact_all'] + 50.0) % 100.0
        json.dump(s2, open(os.path.join(ff2, 'summary.json'), 'w'))
        out2 = os.path.join(td, 'SSH2')
        assert SS.main(['--out', out2] + [(ff2 if c == ff else c) for c in ev]) == 4
        assert os.path.exists(os.path.join(out2, 'DEVCHECK_FAILED.json')) and not os.path.exists(os.path.join(out2, 'summary.json')) and not os.path.exists(os.path.join(out2, 'preds_val_ssh.json'))
        ff2b = os.path.join(td, 'SSHF2b')                                        # the other direction: the rate here is lower than the fit's
        shutil.copytree(ff, ff2b)
        s2 = json.load(open(os.path.join(ff2b, 'summary.json')))
        s2['dev']['ssh']['exact_all'] = s2['dev']['ssh']['exact_all'] + 30.0
        json.dump(s2, open(os.path.join(ff2b, 'summary.json'), 'w'))
        out2b = os.path.join(td, 'SSH2b')
        assert SS.main(['--out', out2b] + [(ff2b if c == ff else c) for c in ev]) == 4
        assert json.load(open(os.path.join(out2b, 'DEVCHECK_FAILED.json')))['dev_check']['diff'] == pytest.approx(-30.0) and not os.path.exists(os.path.join(out2b, 'summary.json'))
        # a head file that changed after the fit
        ff3 = os.path.join(td, 'SSHF3')
        shutil.copytree(ff, ff3)
        SS.save_head(os.path.join(ff3, 'head.npz'), head, theta * 0.5 if np.isfinite(theta) else 0.5, L, H)
        with pytest.raises(SystemExit):
            SS.main(['--out', os.path.join(td, 'SSH3')] + [(ff3 if c == ff else c) for c in ev])
        # never overwrite
        with pytest.raises(SystemExit):
            SS.main(['--out', out] + ev)
        # ---------------- a head that passes every sentence: the cap of three, several paragraphs; and the two degraded forms
        F = L * H + SS.N_EXTRA
        flat = dict(kind='lin', mu=np.zeros(F), sd=np.ones(F), w=np.zeros(F), b=0.0)           # p = 0.5 for every sentence
        ff4 = os.path.join(td, 'SSHF4')
        shutil.copytree(ff, ff4)
        SS.save_head(os.path.join(ff4, 'head.npz'), flat, 0.5, L, H)
        s4 = json.load(open(os.path.join(ff4, 'summary.json')))
        s4['kind'] = 'lin'
        s4['head']['sha256'] = SS.M.file_sha256(os.path.join(ff4, 'head.npz'))
        s4['dev']['ssh'] = json.loads(json.dumps(SS.rule_readout(dev_s, [SS.choose(np.full(len(x['ntok']), 0.5), 0.5) for x in dev_s])))
        json.dump(s4, open(os.path.join(ff4, 'summary.json'), 'w'))

        def degrade(ag, batch, j, max_ctx, **kw):
            items = spy_sf(ag, batch, j, max_ctx, **kw)
            if batch[0]['id'].endswith('h'):
                return items                                                 # the dev check sees the real features
            if j == 0:
                return [dict(it, spans=None, para=[], ntok=[], mass=None) for it in items]          # the sentences could not be located
            if j == 1:
                return [dict(it, para=[-1] * len(it['para'])) for it in items]                         # the paragraphs could not be named
            return items
        feats.clear()
        pw.clear()
        made.clear()
        monkeypatch.setattr(SS, 'sent_features', degrade)
        monkeypatch.setattr(SS, 'WIN_CAP', 20)                                   # the tiny windows are short: a cap that bites
        out4 = os.path.join(td, 'SSH4')
        assert SS.main(['--out', out4] + [(ff4 if c == ff else c) for c in ev]) == 0
        s = json.load(open(os.path.join(out4, 'summary.json')))
        assert s['dev_check']['ok'] and s['head']['kind'] == 'lin' and s['head']['theta'] == 0.5
        P = made[0]
        ev_items = {(qid, j): it for qid, j, _mc, it in feats if not qid.endswith('h')}
        ptr_win = {(x[0], x[1]): x[6] for x in pw if x[2] == 'ptr' and x[5] == 64}
        assert set(ptr_win) == {(r['id'], 0) for r in va + fr} and {x[4] for x in pw} == {int(PTR_LAYER)}    # the fallback: B-PTR's window at the pointer layer
        n_multi, cap_seen = 0, {}
        for _tag, i, ids, ws in P.sent:
            for qid, w in zip(ids, ws):
                ex, it = by[qid], ev_items[(qid, i)]
                ch = [0, 1, 2][:len(it['spans'])]                             # all pass with equal p: the first three
                if i == 0:
                    full = ptr_win[(qid, 0)]
                elif i == 1:
                    full = [int(t) for r in ch for t in it['ids'][it['nb'] + it['spans'][r][0]:it['nb'] + it['spans'][r][1]]]
                else:
                    picks = [(it['para'][r], it['spans'][r][2]) for r in ch]
                    full = [int(t) for t in P.ag.ids(BS.titled(ex, i, picks))]
                    n_multi += len({p for p, _s in picks}) > 1
                    assert P.ag.tok.decode(full).lower().replace(' ', '').count('title:') == len({p for p, _s in picks})
                assert full and w == full[:20]
                cap_seen[(qid, i)] = len(full) > 20
        assert n_multi > 0 and sum(cap_seen.values()) > 0 and not all(cap_seen.values())
        for spn, rs in (('val', va), ('fresh', fr)):
            w = s[spn]['ssh']['windows']
            assert w['forms'] == dict(titled=2 * len(rs), untitled=len(rs), fallback=len(rs), none=0) and w['empty_rate'] == 0.0 and w['over_max'] > 0
            recs = json.load(open(os.path.join(out4, f'preds_{spn}_ssh.json')))
            for r in recs:
                assert [x['form'] for x in r['sent']] == ['fallback', 'untitled', 'titled', 'titled'] and not r['sent'][0]['exact'] and r['sent'][0]['n_sent'] == 0 and r['sent'][0]['p_max'] is None
                assert all(x['n_sent'] == min(3, x['n_pass']) for x in r['sent'][1:]) and all(x['n_tok'] > 0 and x['text'] for x in r['sent'])
                assert [x['capped'] for x in r['sent']] == [cap_seen[(r['id'], i)] for i in range(N)] and all(x['n_tok'] <= 20 and not (x['capped'] and x['exact']) for x in r['sent'])
            assert w['capped_sent'] == sum(cap_seen[(r['id'], i)] for r in recs for i in range(N))
        assert s['consts']['win_cap'] == 20
        # ---------------- a head that passes exactly the supporting sentences; a cap that some windows meet exactly; VAL only
        orc = dict(kind='lin', mu=np.zeros(F), sd=np.ones(F), w=np.eye(F)[0], b=0.0)               # p = sigmoid(log(mass[:, 0] + eps))
        want_sent, lens = {}, {}
        for ex in va:
            for i in range(N):
                it = ev_items[(ex['id'], i)]
                lab, _n, complete = SS.sentence_labels(ex, i, it['spans'], it['para'], it['shortened'])
                pos = [k for k, v2 in enumerate(lab) if v2]
                full = [int(t) for t in P.ag.ids(BS.titled(ex, i, [(it['para'][r], it['spans'][r][2]) for r in pos[:3]]))] if pos else []
                want_sent[(ex['id'], i)] = (lab, pos, complete, full)
                if pos:
                    lens[(ex['id'], i)] = len(full)
        assert len(lens) == 2 * len(va)

        def oracle(ag, batch, j, max_ctx, **kw):
            items = spy_sf(ag, batch, j, max_ctx, **kw)
            if batch[0]['id'].endswith('h'):
                return items
            res = []
            for ex, it in zip(batch, items):
                lab = SS.sentence_labels(ex, j, it['spans'], it['para'], it['shortened'])[0]
                m = np.zeros_like(it['mass'])
                m[np.asarray(lab, dtype=bool), 0] = 1e6
                res.append(dict(it, mass=m))
            return res
        ff5 = os.path.join(td, 'SSHF5')
        shutil.copytree(ff, ff5)
        SS.save_head(os.path.join(ff5, 'head.npz'), orc, 0.5, L, H)
        s5 = json.load(open(os.path.join(ff5, 'summary.json')))
        s5['kind'] = 'lin'
        s5['head']['sha256'] = SS.M.file_sha256(os.path.join(ff5, 'head.npz'))
        s5['dev']['ssh'] = json.loads(json.dumps(SS.rule_readout(dev_s, [SS.choose(SS.head_prob(orc, SS.build_x(x['mass'], x['none_logp'], x['ntok'])), 0.5) for x in dev_s])))
        json.dump(s5, open(os.path.join(ff5, 'summary.json'), 'w'))
        monkeypatch.setattr(SS, 'sent_features', oracle)
        n_eq = n_cut = n_lost = n_exact = 0
        for name, cap in (('SSH5', max(lens.values())), ('SSH6', min(lens.values()) - 3)):       # the longest window meets the cap exactly; every window is cut
            feats.clear()
            monkeypatch.setattr(SS, 'WIN_CAP', cap)
            out5 = os.path.join(td, name)
            assert SS.main(['--out', out5, '--splits', 'val'] + [(ff5 if c == ff else c) for c in ev]) == 0
            s = json.load(open(os.path.join(out5, 'summary.json')))
            assert s['splits'] == ['val'] and 'fresh' not in s and not os.path.exists(os.path.join(out5, 'preds_fresh_ssh.json')) and s['consts']['win_cap'] == cap
            assert not [1 for qid, _j, _mc, _it in feats if qid.endswith('f')]        # no sender pass on the other split
            recs = json.load(open(os.path.join(out5, 'preds_val_ssh.json')))
            for r in recs:
                ex = by[r['id']]
                for i, x in enumerate(r['sent']):
                    lab, pos, complete, full = want_sent[(r['id'], i)]
                    if not pos:
                        assert x['silent'] and x['form'] == 'none' and not x['capped'] and x['exact'] == bool(complete) and x['n_tok'] == 0
                        continue
                    over = len(full) > cap
                    assert x['form'] == 'titled' and x['capped'] == over and x['n_tok'] == min(len(full), cap) and x['n_sent'] == min(3, len(pos))
                    assert x['exact'] == (complete and len(pos) <= 3 and not over) and x['sup_n'] == len(ex['sup'][i])
                    whole = BS.sup_hits(ex, i, P.ag.tok.decode(full[:cap], skip_special_tokens=True), None)[0]
                    assert x['sup_hit'] == (int(sum(whole)) if over else min(3, len(pos)))    # a cut window is judged by its text, not by what was chosen
                    n_eq += len(full) == cap
                    n_exact += x['exact']
                    n_cut += over
                    n_lost += over and int(sum(whole)) < min(3, len(pos))
        assert n_eq > 0 and n_exact > 0 and n_cut > 0 and n_lost > 0


def test_features_contain_the_pointer():
    """the features against the attention read directly, and against the sentence pointer of l8_ptr (layer l, mean over heads, the two
    largest sentences): same adapter, same prompt, same row, same spans"""
    import torch
    import l1_model as M
    N = 4
    rows = T7.rows_for(8, N)
    for r in rows:                                                           # sentences of unequal length (nothing here reads the annotation)
        for sh in r['shards']:
            for para in sh:
                para[1][0] = para[1][0] + ' and the answer here is a fact'
    tiny = M.tiny_models(rows + [L7.TINY_WORDS], 5)

    class A:
        no_grad_ckpt, lora_r, lora_alpha, lora_dropout, layer_frac, b0_from, hf_cache = True, M.LORA_R, M.LORA_ALPHA, 0.0, M.LAYER_FRAC, None, None
    ag, _b0 = L7.build_agent(A, tiny, torch.device('cpu'))
    ag.add_role('tsend')
    ag.use('tsend')
    g = torch.Generator().manual_seed(0)
    n_b = 0
    for name, prm in ag.decoder.named_parameters():                          # a fresh adapter is the identity: make tsend differ from the default
        if 'lora_B' in name and 'tsend' in name:
            prm.data.copy_(0.3 * torch.randn(prm.shape, generator=g))
            n_b += 1
    assert n_b > 0

    @torch.no_grad()
    def direct(ex, j, role):
        ag.use(role)
        ag.eval()
        ids, n_doc, tr, _fit = PT.fit_with_doc_ex(ag, ex, j, lambda e: L7.sender_parts(e, j), 400)
        assert not tr
        Ab = ag.assemble([(ids, [], [])], None, 'right', embeds=False)
        out = ag.decoder(input_ids=Ab['ids'], attention_mask=Ab['mask'], output_attentions=True, use_cache=False)
        s0 = int(Ab['start'][0])
        last = s0 + len(ids) - 1
        lp = float(torch.log_softmax(ag.lm_head(out.last_hidden_state[0, last][None]).float()[0], -1)[ag.ids(PT.NONE_TEXT)[0]])
        return [a[0].float() for a in out.attentions], s0 + (1 if ag.bos is not None else 0), last, lp

    n_len = set()
    for j in range(N):
        items = SS.sent_features(ag, rows, j, 400, sub_batch=3)
        for b in (0, 3, 7):                                                  # the last one sits alone in its sub-batch
            it = items[b]
            att, d0, last, lp = direct(rows[b], j, 'tsend')
            L, H = len(att), att[0].shape[0]
            assert (it['n_layers'], it['n_heads']) == (L, H) and it['mass'].shape == (len(it['spans']), L * H) and abs(it['none_logp'] - lp) < 1e-5
            assert it['ntok'] == [hi - lo for lo, hi, _t in it['spans']]
            n_len |= set(it['ntok'])
            for k, (lo, hi, _t) in enumerate(it['spans']):
                for l_ in range(L):
                    for h in range(H):
                        assert abs(float(it['mass'][k, l_ * H + h]) - float(att[l_][h, last, d0 + lo:d0 + hi].sum())) < 1e-5
            _att, _d0, _last, lp_default = direct(rows[b], j, 'default')
            assert abs(lp_default - lp) > 1e-4                                   # the adapter matters in this test
    assert len(n_len) > 1
    for layer in (0, 1):
        for j in range(N):
            items = SS.sent_features(ag, rows, j, 400, sub_batch=3)
            wins, nones, info = PT.pointer_windows(ag, rows, j, 'ptrs', layer, PT.SENT_FALLBACK_K * 2, 400, sent_m=2)
            for b, ex in enumerate(rows):
                it = items[b]
                H = it['n_heads']
                assert abs(it['none_logp'] - info['none_logp'][b]) < 1e-5 and it['argmax_none'] == bool(nones[b])
                sc = SS.layer_score(it['mass'], layer, H)
                gap = np.sort(sc)[::-1]
                if len(sc) > 2 and gap[1] - gap[2] < 1e-6:
                    continue                                                 # a tie at the cut: the order of the sums may differ
                pick = SS.top_m(sc, 2)
                assert ' '.join(it['spans'][r][2] for r in pick) == info['texts'][b]
                assert [int(t) for r in pick for t in it['ids'][it['nb'] + it['spans'][r][0]:it['nb'] + it['spans'][r][1]]] == [int(t) for t in wins[b]]
