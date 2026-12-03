"""tests of l8_pa.py (D8-98 appendix 38 / 39): the gates without a threshold, the general path against l8_pf, the checks that a training
job really trains, and the tiny CLI"""
import copy
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import pytest  # noqa: E402
import torch  # noqa: E402
import l1_data as D  # noqa: E402
import l1_model as M  # noqa: E402
import l7_nagents as L7  # noqa: E402
import l8_bsp as BS  # noqa: E402
import l8_pa as PA  # noqa: E402
import l8_pf as PF  # noqa: E402
import l8_ptr as PT  # noqa: E402
import l8_ssh as SS  # noqa: E402
import test_l7_nagents as T7  # noqa: E402
import test_l8_bsp as TB  # noqa: E402
import test_l8_pf as TP  # noqa: E402

L7RUNNER = os.path.join(HERE, 'l7_nagents.py')
LAYER = TP.LAYER


# ================================================================ pure helpers
def test_silent_rule():
    assert PA.silent_rule('a', [-1.0, None, 0.0]) == [False, False, False] and PA.silent_rule('n', [-1.0, None, 0.0]) == [True, True, True]
    assert PA.silent_rule('a', []) == [] and PA.silent_rule('n', []) == [] and PA.silent_rule('k2', []) == []
    assert PA.silent_rule('k2', [-0.1, -3.0, -0.5, -2.0]) == [True, False, True, False]          # the two smallest speak
    assert PA.silent_rule('k2', [-3.0, -2.0, -0.5, -0.1]) == [False, False, True, True]
    assert PA.silent_rule('k2', [-1.0, -1.0, -1.0, -2.0]) == [False, True, True, False]          # a tie goes to the lower agent index
    assert PA.silent_rule('k2', [-1.0, -1.0, -1.0, -1.0]) == [False, False, True, True]
    assert PA.silent_rule('k2', [None, 5.0, 4.0]) == [True, False, False]                        # a real scalar, however large, goes before a missing one
    assert PA.silent_rule('k2', [None, -0.1, None, None]) == [False, False, True, True]          # the missing ones in index order
    assert PA.silent_rule('k2', [None, None, -0.1, None]) == [False, True, False, True]
    assert PA.silent_rule('k2', [-5.0]) == [False] and PA.silent_rule('k2', [-5.0, 1.0]) == [False, False]
    for bad in ('g', 'gp', 'o', 'k3', ''):
        with pytest.raises(ValueError):
            PA.silent_rule(bad, [-1.0, -2.0])
    assert (PA.TOP_K, PA.NEW_GATES, PA.GATES, PA.WATCH_EVERY, PA.WATCH_UNTIL, PA.MSG_K32) == (2, ('a', 'k2', 'n'), ('g', 'gp', 'o', 'a', 'k2', 'n'), 50, 0.9, 'k32')
    assert PA.SCRIPTS[0] == 'l8_pa.py' and PA.SCRIPTS[1:] == tuple(PF.SCRIPTS) and PA.JOBS == ('eval', 'recv', 'gen', 'ver', 'evalk')


def test_parse_and_split():
    assert PA.parse_msg('par/a') == ('par', 'a') and PA.parse_msg('s2/k2') == ('s2', 'k2') and PA.parse_msg('par/n') == ('par', 'n') and PA.parse_msg('k32') == (None, None)
    for bad in ('par/g', 'par/gp', 'par/o', 'par', 'k64', 's3/a', 'par/a/x', '', 'a/par'):
        with pytest.raises(SystemExit):
            PA.parse_msg(bad)
    assert PA.split_job(['--job', 'recv', '--x', '1']) == ('recv', ['--x', '1']) and PA.split_job(['--x', '1']) == ('eval', ['--x', '1'])
    assert PA.split_job(['--y', '--job=gen', '--z']) == ('gen', ['--y', '--z']) and PA.split_job(['--job', 'recv', '--job', 'ver']) == ('ver', [])
    assert PA.split_job([]) == ('eval', [])
    for bad in (['--job'], ['--job', 'train'], ['--job=pf'], ['--a', '--job']):
        with pytest.raises(SystemExit):
            PA.split_job(bad)


class Roles:
    def __init__(self):
        self.roles = {'r': [torch.zeros(4), torch.zeros(2)], 'other': [torch.zeros(3)]}


def test_state_and_watch(monkeypatch):
    a = dict(x=torch.zeros(3), y=torch.ones(2))
    b = dict(x=torch.zeros(3), y=torch.ones(2))
    assert PA.state_change(a, b) == dict(tensors=2, changed=0, max_abs=0.0)
    with pytest.raises(RuntimeError, match='nothing was trained'):
        PA.require_trained(PA.state_change(a, b), 'lab')
    with pytest.raises(RuntimeError):
        PA.require_trained(PA.state_change({}, {}), 'lab')
    b['y'] = torch.tensor([1.0, 1.5])
    ch = PA.state_change(a, b)
    assert ch == dict(tensors=2, changed=1, max_abs=0.5)
    PA.require_trained(ch, 'lab')
    b['x'] = torch.tensor([0.0, -2.0, 0.0])
    assert PA.state_change(a, b) == dict(tensors=2, changed=2, max_abs=2.0)
    with pytest.raises(ValueError):
        PA.state_change(a, dict(x=torch.zeros(3)))
    # an adapter that moves at every step passes; the batches come through unchanged
    ag = Roles()
    assert PA.fingerprint(ag, 'r') == 0.0
    out = []
    for k in PA.watched(iter(range(10)), ag, 'r', 10, 'lab', every=2):
        out.append(k)
        ag.roles['r'][1] += 1.0
    assert out == list(range(10)) and PA.fingerprint(ag, 'r') == 20.0
    # an adapter that never moves stops at the first check (after `every` steps); another adapter that moves does not help
    ag, seen = Roles(), []
    with pytest.raises(RuntimeError, match='not being trained'):
        for k in PA.watched(iter(range(10)), ag, 'r', 10, 'lab', every=2):
            seen.append(k)
            ag.roles['other'][0] += 1.0
    assert seen == [0, 1]
    # ... one that stops moving is caught at the next check
    ag, seen = Roles(), []
    with pytest.raises(RuntimeError, match=r'steps 4\.\.6'):
        for k in PA.watched(iter(range(20)), ag, 'r', 20, 'lab', every=2):
            seen.append(k)
            if k < 3:
                ag.roles['r'][0] -= 0.5
    assert seen == [0, 1, 2, 3, 4, 5]
    # no check beyond WATCH_UNTIL of the planned steps (the learning rate ends at 0), none before the first step
    ag, seen = Roles(), []
    for k in PA.watched(iter(range(6)), ag, 'r', 4, 'lab', every=2):         # checks before batch 2 only (4 > 0.9 * 4)
        seen.append(k)
        if k < 2:
            ag.roles['r'][0] += 1.0
    assert seen == list(range(6))
    # a move whose signed sum is 0 is a move
    ag, seen = Roles(), []
    for k in PA.watched(iter(range(6)), ag, 'r', 6, 'lab', every=1):
        seen.append(k)
        ag.roles['r'][0] += torch.tensor([1.0, -1.0, 0.0, 0.0]) * (1 if k % 2 == 0 else -0.5)
    assert seen == list(range(6))
    # the checks run up to WATCH_UNTIL of the steps: frozen from step 5 of 10 on is caught before batch 8
    ag, seen = Roles(), []
    with pytest.raises(RuntimeError, match=r'steps 6\.\.8'):
        for k in PA.watched(iter(range(10)), ag, 'r', 10, 'lab', every=2):
            seen.append(k)
            if k < 5:
                ag.roles['r'][0] += 1.0
    assert seen == list(range(8))
    # ... the step WATCH_UNTIL * steps itself included: frozen from step 6 of 10 on, checks at 3, 6, 9
    ag, seen = Roles(), []
    with pytest.raises(RuntimeError, match=r'steps 6\.\.9'):
        for k in PA.watched(iter(range(10)), ag, 'r', 10, 'lab', every=3):
            seen.append(k)
            if k < 6:
                ag.roles['r'][0] += 1.0
    assert seen == list(range(9))
    # the default interval is the module constant, read at call time
    monkeypatch.setattr(PA, 'WATCH_EVERY', 3)
    ag, seen = Roles(), []
    with pytest.raises(RuntimeError, match=r'steps 0\.\.3'):
        for k in PA.watched(iter(range(10)), ag, 'r', 10, 'lab'):
            seen.append(k)
    assert seen == [0, 1, 2]
    # watched_loop: l7_nagents.train_loop reads its batches through the watch, and is put back afterwards (also after an error)
    calls = []

    def fake_loop(ag_, role, step_fn, stream, steps, *a_, **k_):
        calls.append((role, steps, a_, k_))
        got = []
        for x in stream:
            got.append(x)
            ag_.roles[role][0] += 1.0
        return got
    monkeypatch.setattr(L7, 'train_loop', fake_loop)
    ag = Roles()
    assert PA.watched_loop(lambda x: L7.train_loop(ag, 'r', None, iter([1, 2, 3, 4]), 4, 'args', lr=0.1), 0) == [1, 2, 3, 4]
    assert L7.train_loop is fake_loop and calls == [('r', 4, ('args',), dict(lr=0.1))]

    def frozen_loop(ag_, role, step_fn, stream, steps, *a_, **k_):
        return list(stream)
    monkeypatch.setattr(L7, 'train_loop', frozen_loop)
    with pytest.raises(RuntimeError, match='not being trained'):
        PA.watched_loop(lambda: L7.train_loop(Roles(), 'r', None, iter(range(8)), 8))
    assert L7.train_loop is frozen_loop
    # a non-finite adapter is an error, not "no change"
    with pytest.raises(RuntimeError, match='non-finite'):
        PA.state_change(dict(a=torch.zeros(2)), dict(a=torch.tensor([0.0, float('nan')])))
    with pytest.raises(RuntimeError, match='non-finite'):
        PA.state_change(dict(a=torch.zeros(2), b=torch.zeros(1)), dict(a=torch.ones(2), b=torch.tensor([float('inf')])))
    ag, seen = Roles(), []
    with pytest.raises(RuntimeError, match='non-finite'):
        for k in PA.watched(iter(range(6)), ag, 'r', 6, 'lab', every=2):
            seen.append(k)
            ag.roles['r'][0] += float('nan') if k == 1 else 1.0
    assert seen == [0, 1]
    # at least USABLE of the planned steps
    assert PA.USABLE == 0.9
    u = lambda done, planned: PA.usable(dict(steps_done=done, steps_planned=planned))    # noqa: E731
    assert u(2500, 2500) and u(2250, 2500) and not u(2249, 2500) and u(9, 10) and not u(8, 10) and u(1125, 1250) and not u(1124, 1250)
    assert not u(0, 0) and not u(5, 0) and not u(0, 10) and not PA.usable({}) and not PA.usable(None) and not PA.usable(dict(steps_done=5)) and not PA.usable(dict(steps_planned=5))
    PA.require_usable(dict(steps_done=9, steps_planned=10), 'lab')
    with pytest.raises(PA.Undertrained, match='8/10 steps'):
        PA.require_usable(dict(steps_done=8, steps_planned=10, stopped='soft'), 'lab')
    assert issubclass(PA.Undertrained, RuntimeError) and not issubclass(PA.Undertrained, M.Deadline)


# ================================================================ the prompter on controlled features
def base_ctrl(ag, r, h0, h1, u0, u1, gp, gk):
    """the four slots of test_l8_pf.test_prompter: log p(none) h0 -3.0, h1 -0.5, u0 -1.0, u1 -0.2"""
    other_k = lambda i: 1 - gk[i]                                                # noqa: E731
    return {
        (r['id'], h0): TP.feats(ag, r, h0, TP.onehot(r, h0, {(gp[h0], gk[h0]): 0.6, ((gp[h0] + 1) % len(r['shards'][h0]), 0): 0.3}), -3.0),
        (r['id'], h1): TP.feats(ag, r, h1, TP.onehot(r, h1, {((gp[h1] + 1) % len(r['shards'][h1]), 1): 0.5, (gp[h1], gk[h1]): 0.2, (gp[h1], other_k(h1)): 0.1}), -0.5),
        (r['id'], u0): TP.feats(ag, r, u0, TP.onehot(r, u0, {(0, 0): 0.4, (1, 1): 0.35}), -1.0),
        (r['id'], u1): TP.feats(ag, r, u1, TP.onehot(r, u1, {(0, 1): 0.9}), -0.2),
    }


def test_prompter(monkeypatch):
    r, h0, h1, u0, u1, gp, gk = TP.scene()
    ag = TB.FakeAg()
    tau = -1.0
    ctrl = base_ctrl(ag, r, h0, h1, u0, u1, gp, gk)
    calls = []
    monkeypatch.setattr(SS, 'sent_features', TP.fake_features(ctrl, calls))

    def boom(*_a, **_k):
        raise AssertionError('the fallback pointer was called')
    monkeypatch.setattr(PT, 'pointer_windows', boom)
    for bad in (('s3', 'a'), ('par', 'k3'), ('par', 'x'), ('s2t', 'k2')):
        with pytest.raises(ValueError):
            PA.PaPrompter(ag, 4, 400, 4, 0, LAYER, bad[0], bad[1])
    for gate in ('g', 'gp'):
        with pytest.raises(ValueError):
            PA.PaPrompter(ag, 4, 400, 4, 0, LAYER, 'par', gate)                   # the gates of l8_pf still need their tau
    want_silent = dict(a=set(), n={h0, h1, u0, u1}, k2={h1, u1})                 # k2: h0 (-3.0) and u0 (-1.0) are the two smallest
    for content in PF.CONTENTS:
        ref = PF.PfPrompter(ag, 4, 400, 4, 0, LAYER, content, 'g', tau=float('inf'))             # the parent's content rule with nobody silent
        full = ref.all_windows([r], 'ref')
        rs = [ref.slots[('ref', r['id'], i)] for i in range(4)]
        assert all(full[i][0] and not rs[i]['silent'] for i in range(4))
        for gate in PA.NEW_GATES:
            calls.clear()
            P = PA.PaPrompter(ag, 4, 400, 4, 0, LAYER, content, gate)
            assert (P.gate, P.tau, P.content, P.rule) == (gate, None, content, None)
            w1 = P.windows([r], u1, 'val/x')                                     # asking for ONE agent makes the windows of all four
            assert sorted(calls) == [((r['id'],), j, 400) for j in range(4)]
            W = P.all_windows([r], 'val/x')
            assert len(calls) == 4 and W[u1] == w1                               # cached: no second sender pass
            sil = want_silent[gate]
            for i in range(4):
                s = P.slots[('val/x', r['id'], i)]
                assert s['silent'] == s['silent1'] == (i in sil) and not s['second'] and s['pair_para'] is None
                assert W[i][0] == ([] if i in sil else full[i][0]) and s['n_tok'] == len(W[i][0])
                for k in ('informed', 'cls', 'form', 'capped', 'shortened', 'n_sent', 'none_logp', 'argmax_none', 'sup_n', 'sup_hit', 'sup_start', 'text'):
                    assert s[k] == rs[i][k], (content, gate, i, k)               # the content is the parent's, kept when the gate silences
            st = P.window_stats('val/x', [r])
            assert st['n'] == 4 and st['empty_rate'] == len(sil) / 4 and st['second_informed'] == 0 == st['second_uninformed'] and st['questions_changed'] == 0
            assert st['silent_given_informed'] == st['silent1_given_informed'] == 50.0 * len(sil & {h0, h1})
            assert st['silent_given_uninformed'] == st['silent1_given_uninformed'] == 50.0 * len(sil & {u0, u1})
            assert st['questions_all_sup_sent'] == (100.0 if (gate == 'a' and content == 's2') else 0.0)   # h1 alone points at the wrong paragraph (par)
            assert st['informed_all_sup_sent'] == 50.0 * (int(h0 not in sil) + int(h1 not in sil and content == 's2'))
            g = st['gate']
            assert g['n'] == 4 and g['tau'] is None and g['fired_given_informed'] == len(sil & {h0, h1}) / 2 and g['fired_given_uninformed'] == len(sil & {u0, u1}) / 2
            assert st['forms'] == dict(titled=4, untitled=0, fallback=0) and st['forms_sent']['titled'] == 4 - len(sil)
            if gate == 'n':
                assert st['tokens_mean_nonempty'] is None
            P.reset()
            assert P.slots == {} and P.g_score == []
    with pytest.raises(ValueError):
        PA.PaPrompter(ag, 4, 400, 4, 0, LAYER, 'par', 'a').windows([dict(r, id=None)], 0, 't')

    def run(c, content='par', gate='k2', rows=(r,)):
        monkeypatch.setattr(SS, 'sent_features', TP.fake_features(c, calls))
        P = PA.PaPrompter(ag, 4, 400, 4, 0, LAYER, content, gate)
        W = P.all_windows(list(rows), 't')
        return P, W, [[P.slots[('t', row['id'], i)] for i in range(4)] for row in rows]

    # k2 reads the scalars of ALL agents of the question: one scalar changes -> other speakers
    c2 = dict(ctrl)
    c2[(r['id'], u1)] = dict(ctrl[(r['id'], u1)], none_logp=-9.0)
    _P, W, sl = run(c2)
    assert [s['silent'] for s in sl[0]] == [i not in (u1, h0) for i in range(4)] and W[u1][0] and W[h0][0] and W[u0][0] == [] and W[h1][0] == []
    # a tie for the second place goes to the lower agent index
    c3 = dict(ctrl)
    c3[(r['id'], h1)] = dict(ctrl[(r['id'], h1)], none_logp=-1.0)                 # h1 and u0 both -1.0
    _P, W, sl = run(c3)
    assert [s['silent'] for s in sl[0]] == [i not in (h0, min(h1, u0)) for i in range(4)]
    # per question: in a batch of two rows every row is ranked on its own
    rb = copy.deepcopy(r)
    rb['id'] = 'second-row'
    cb = dict(ctrl)
    cb.update({('second-row', i): dict(ctrl[(r['id'], i)], none_logp=lp) for i, lp in ((h0, -0.1), (h1, -4.0), (u0, -0.3), (u1, -5.0))})
    P, W, sl = run(cb, rows=(rb, r))
    assert [s['silent'] for s in sl[0]] == [i not in (h1, u1) for i in range(4)] and [s['silent'] for s in sl[1]] == [i not in (h0, u0) for i in range(4)]
    assert P.window_stats('t', [r, rb])['empty_rate'] == 0.5 and W[h1][0] and W[h1][1] == []
    # a slot without sentence spans sends BSP's fallback window; without a scalar it comes last under k2
    lp_fb = [None]

    pw_calls = []

    def fake_pw(ag_, exs, j, source, layer, k, max_ctx, sub_batch=None, sent_m=0, span_cache=None):
        pw_calls.append(([ex['id'] for ex in exs], j, source, layer, k, max_ctx, sent_m))
        return [ag.ids(' '.join(['w'] * 200))], [False], dict(texts=[None], none_logp=[lp_fb[0]], shortened=[False])
    monkeypatch.setattr(PT, 'pointer_windows', fake_pw)
    c9 = dict(ctrl)
    c9[(r['id'], h0)] = TP.feats(ag, r, h0, [0.0] * TP.n_sent(r, h0), -3.0, nospan=True)
    for gate, silent in (('a', False), ('n', True), ('k2', True)):
        P, W, sl = run(c9, gate=gate)
        s = sl[0][h0]
        assert s['form'] == 'fallback' and s['none_logp'] is None and s['silent'] == silent and s['capped'] and W[h0][0] == ([] if silent else ag.ids(' '.join(['w'] * PF.CAP['par'])))
        assert P.window_stats('t', [r])['gate']['n'] == 3                        # the slot without a scalar is not in the gate statistics
    assert pw_calls and all(c == ([r['id']], h0, 'ptrs', LAYER, PT.SENT_FALLBACK_K * PF.SENT_M, 400, PF.SENT_M) for c in pw_calls)
    _P, W, sl = run(c9, gate='k2')
    assert [s['silent'] for s in sl[0]] == [i not in (u0, h1) for i in range(4)]   # -1.0 and -0.5 are now the two smallest
    lp_fb[0] = -7.0
    _P, W, sl = run(c9, gate='k2')
    assert [s['silent'] for s in sl[0]] == [i not in (h0, u0) for i in range(4)] and sl[0][h0]['none_logp'] == -7.0
    # ---- the general path against l8_pf: with the rule of g / o it gives the parent's slots, windows and statistics exactly
    lp_fb[0] = -0.5
    rules = dict(g=lambda ex, sts: [st['none_logp'] is not None and st['none_logp'] > tau for st in sts], o=lambda ex, sts: [not st['informed'] for st in sts])
    cd = dict(cb)
    cd[(r['id'], h1)] = TP.feats(ag, r, h1, [0.0] * TP.n_sent(r, h1), -0.5, nospan=True)        # one fallback slot (silent under g)
    cd[('second-row', u0)] = TP.feats(ag, rb, u0, [0.0] * TP.n_sent(rb, u0), -0.5, nospan=True)
    monkeypatch.setattr(SS, 'sent_features', TP.fake_features(cd, calls))
    for content in PF.CONTENTS:
        for gate in ('g', 'o'):
            for fb in (-0.5, -2.0, None):
                lp_fb[0] = fb
                A = PF.PfPrompter(ag, 4, 400, 4, 0, LAYER, content, gate, tau=(tau if gate == 'g' else None))
                B = PA.PaPrompter(ag, 4, 400, 4, 0, LAYER, content, gate, tau=(tau if gate == 'g' else None))
                B.rule = rules[gate]
                pw_calls.clear()
                WA = A.all_windows([r, rb], 't')
                ca = list(pw_calls)
                pw_calls.clear()
                WB = B.all_windows([r, rb], 't')
                assert ca == pw_calls and len(ca) == 2                           # the fallback pointer is asked the same things
                assert WA == WB and A.slots == B.slots and A.span_cache == B.span_cache and len(A.slots) == 8, (content, gate, fb)
                assert (A.g_score, A.g_unin, A.g_arg, A.g_fired) == (B.g_score, B.g_unin, B.g_arg, B.g_fired)
                assert A.window_stats('t', [r, rb]) == B.window_stats('t', [r, rb])
                assert any(s['form'] == 'fallback' for s in A.slots.values()) and any(s['silent'] for s in A.slots.values()) and any(not s['silent'] for s in A.slots.values())
    # ... and without a rule the gates of l8_pf run the parent's code (gp included)
    lp_fb[0] = -0.5
    for content in PF.CONTENTS:
        for gate in PF.GATES:
            A = PF.PfPrompter(ag, 4, 400, 4, 0, LAYER, content, gate, tau=(None if gate == 'o' else tau))
            B = PA.PaPrompter(ag, 4, 400, 4, 0, LAYER, content, gate, tau=(None if gate == 'o' else tau))
            assert A.all_windows([r, rb], 't') == B.all_windows([r, rb], 't') and A.slots == B.slots and (B.gate, B.tau) == (A.gate, A.tau)
    # a rule must decide for every agent
    B = PA.PaPrompter(ag, 4, 400, 4, 0, LAYER, 'par', 'a')
    B.rule = lambda ex, sts: [True]
    with pytest.raises(ValueError):
        B.all_windows([r], 't')


# ================================================================ the tiny CLI
def sha(path):
    return M.file_sha256(path)


def test_cli_tiny(monkeypatch):
    N = 4
    real_PF = PF.PfPrompter
    made = []

    class Spy(PA.PaPrompter):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            made.append(self)
    with tempfile.TemporaryDirectory() as td:
        rows = TP.rows_linked(17, N)
        tr, va, fr = rows[:8], rows[8:13], rows[13:17]
        for tag, rs in (('v', va), ('f', fr)):
            for r in rs:
                r['id'] += tag
        paths = {}
        for name, rs in (('train', tr), ('val', va), ('fresh', fr)):
            paths[name] = os.path.join(td, f'{name}.jsonl')
            D.write_jsonl(paths[name], rs)
        common = ['--n-agents', str(N), '--seed', '5', '--val', paths['val'], '--fresh', paths['fresh'], '--tiny', '--keep-preds', '--allow-fallback-data', '--eval-batch', '2', '--gen-batch', '2',
                  '--score-batch', '4', '--max-ctx-tokens', '400', '--k-ev', '4', '--max-new-tokens', '3', '--sel-layer', '1']
        trn = ['--train', paths['train'], '--warmup', '1', '--log-every', '1']
        c7 = common + trn + ['--budget', '8']
        runs = os.path.join(td, 'runs')
        d = lambda name: os.path.join(runs, name)                                # noqa: E731
        ptr = ['--hf-cache', os.path.join(td, 'no-cache'), '--ptr-layer', TP.PTR_LAYER]
        T7.run([L7RUNNER, '--job', 'tsend', '--out', d('TSEND'), '--steps', '2', '--batch', '2', '--stage2-examples', '2'] + c7, td)
        # ---- the defect of l7_nagents.job_recv (appendix 39): its reader is the same after 1 step and after 3 steps
        T7.run([L7RUNNER, '--job', 'recv', '--out', d('L7R1'), '--steps', '1', '--batch', '2'] + c7, td)
        T7.run([L7RUNNER, '--job', 'recv', '--out', d('L7R3'), '--steps', '3', '--batch', '2'] + c7, td)
        st1 = torch.load(os.path.join(d('L7R1'), 'trainable.pt'), map_location='cpu', weights_only=False)['state']
        st3 = torch.load(os.path.join(d('L7R3'), 'trainable.pt'), map_location='cpu', weights_only=False)['state']
        assert PA.state_change(st1, st3)['changed'] == 0
        # ---- recv of this file: it moves
        ts = ['--tsend-from', d('TSEND')] + ptr
        rc = d('PA-RECV')
        seen = dict(stream=[], loop=[])
        real_bs, real_loop = M.batch_stream, L7.train_loop

        def spy_bs(*a_, **k_):
            seen['stream'].append((len(a_[0]), a_[1], a_[2]))
            return real_bs(*a_, **k_)

        real_loss = M.Agent.loss

        def spy_loss(self, *a_, **k_):
            seen.setdefault('loss', []).append((self.active, bool(self.training), sorted({r_ for r_, ps in self.roles.items() if any(q.requires_grad for q in ps)})))
            return real_loss(self, *a_, **k_)

        def spy_loop(ag_, role, step_fn, stream, steps, args_, device, log, label, deadline=None, soft_stop=None, lr=None):
            seen['loop'].append((role, steps, deadline, soft_stop, lr))
            return real_loop(ag_, role, step_fn, stream, steps, args_, device, log, label, deadline, soft_stop, lr=lr)
        sp_calls, vy = [], []
        real_sp, real_tv, real_eb, real_cd0 = L7.Prompter.span_prompt, L7.train_verifier, L7.eval_belief, M.check_deadline

        def spy_sp(self, batch, i, wins, target=None):
            sp_calls.append(([ex['id'] for ex in batch], i, [[list(w) for w in ws] for ws in wins], target))
            return real_sp(self, batch, i, wins, target=target)

        def want_cue_yn(ag_):
            return [int(t) for t in ag_.ids(L7.VERIFY_CUE)], (int(ag_.ids(L7.YES)[0]), int(ag_.ids(L7.NO)[0]))

        def spy_tv(C_, rows_, by_id_, cue_, yn_):
            vy.append(('ver', (list(cue_), tuple(yn_)) == want_cue_yn(C_['ag']), yn_[0] != yn_[1], len(cue_) > 0))
            return real_tv(C_, rows_, by_id_, cue_, yn_)

        def spy_eb(C_, exs_, cue_, yn_, label_):
            vy.append(('eval', (list(cue_), tuple(yn_)) == want_cue_yn(C_['ag']), yn_[0] != yn_[1], len(cue_) > 0))
            return real_eb(C_, exs_, cue_, yn_, label_)

        def short_loop(done):
            def loop(ag_, role, step_fn, stream, steps, *a_, **k_):
                t_ = real_loop(ag_, role, step_fn, stream, steps, *a_, **k_)
                return dict(t_, steps_done=done, complete=False, stopped=f'soft time stop at step {done}/{steps}')
            return loop

        def late_at(mark):
            def late_(deadline, what):
                if mark in what:
                    raise M.Deadline(what)
                return real_cd0(deadline, what)
            return late_
        with monkeypatch.context() as mp:
            mp.setattr(M, 'batch_stream', spy_bs)
            mp.setattr(L7, 'train_loop', spy_loop)
            mp.setattr(M.Agent, 'loss', spy_loss)
            mp.setattr(L7.Prompter, 'span_prompt', spy_sp)
            assert PA.main(['--job', 'recv', '--out', rc, '--msg', 'par/a', '--steps', '3', '--batch', '2', '--val-n', '3', '--train-stop-epoch', '4000000000', '--deadline-epoch', '4100000000']
                           + ts + trn + common) == 0
        assert seen['loss'][:3 * N] == [('recv', True, ['recv'])] * (3 * N)      # every loss: the adapter recv, train mode (dropout as in the other training jobs), only recv takes gradients
        assert seen['stream'] == [(8, 2, 5 + 3)] and seen['loop'] == [('recv', 3, 4100000000.0, 4000000000.0, 1e-4)]      # the stream and the learning rate of l7's job_recv
        trc = [c for c in sp_calls if c[3] == 'answer']
        assert len(trc) == 3 * N and [c[1] for c in trc] == list(range(N)) * 3    # one loss per agent and step, on the prompt that holds the peers' windows
        recv_w = {}
        for ids_, _i, W_, _t in trc:
            assert len(W_) == N and all(len(ws) == 2 for ws in W_) and all(w for ws in W_ for w in ws)                    # everybody sent (par/a)
            for j in range(N):
                for b_, id_ in enumerate(ids_):
                    assert recv_w.setdefault((id_, j), W_[j][b_]) == W_[j][b_]
        assert len({tuple(w) for w in recv_w.values()}) > N                       # the windows differ between the questions
        sp_calls.clear()
        # a malformed training row stops the job before the model is loaded
        badp = os.path.join(td, 'bad_train.jsonl')
        bad_rows = copy.deepcopy(tr)
        bad_rows[-1]['sup'][BS.holders(bad_rows[-1])[0]] = []
        D.write_jsonl(badp, bad_rows)

        def boom(*_a, **_k):
            raise RuntimeError('the model was loaded')
        with monkeypatch.context() as mp:
            mp.setattr(L7, 'build_agent', boom)
            with pytest.raises(ValueError):
                PA.main(['--job', 'recv', '--out', d('XB'), '--msg', 'par/a', '--steps', '1', '--batch', '2', '--train', badp, '--warmup', '1', '--log-every', '1'] + ts + common)
            with pytest.raises(RuntimeError, match='the model was loaded'):
                PA.main(['--job', 'recv', '--out', d('XB2'), '--msg', 'par/a', '--steps', '1', '--batch', '2'] + ts + trn + common)
            # what a job needs, and the splits, are checked before the model is loaded
            for bad in (['--job', 'gen', '--msg', 'par/a'] + ts + trn, ['--job', 'ver', '--msg', 'par/a', '--recv-from', d('PA-RECV')] + ts + trn, ['--job', 'ver', '--msg', 'par/a', '--cands-from', 'x.json'] + ts + trn,
                        ['--job', 'recv', '--msg', 'par/a', '--splits', 'test'] + ts + trn, ['--job', 'recv', '--msg', 'par/a', '--splits', 'val,val'] + ts + trn, ['--job', 'recv', '--msg', 'par/a', '--splits', ''] + ts + trn,
                        ['--job', 'evalk', '--msg', 'k32', '--recv-from', d('PA-RECV')]):
                with pytest.raises(SystemExit):
                    PA.main(bad + ['--out', d('XB3')] + common)
            # never into a directory that holds a result, a checkpoint, candidates or the mark of a failed run
            for old in ('summary.json', 'trainable.pt', 'cands_train.json', 'INCOMPLETE.json'):
                os.makedirs(d('XO-' + old))
                open(os.path.join(d('XO-' + old), old), 'w').close()
                with pytest.raises(SystemExit):
                    PA.main(['--job', 'recv', '--out', d('XO-' + old), '--msg', 'par/a', '--steps', '1', '--batch', '2'] + ts + trn + common)
            # a formal reader / verifier repeats the budget of a D8-97 run; the guards of l8_pf.main
            nt = [x for x in common if x != '--tiny'] + ['--b0-from', 'x']
            rcv = ['--job', 'recv', '--msg', 'par/a', '--steps', '1', '--batch', '2'] + ts + trn
            with pytest.raises(SystemExit):
                PA.main(rcv + ['--out', d('XM1')] + nt)
            with pytest.raises(SystemExit):
                PA.main(['--job', 'ver', '--msg', 'par/a', '--recv-from', rc, '--cands-from', 'x.json'] + ts + trn + ['--out', d('XM1v')] + nt)
            with pytest.raises(RuntimeError, match='the model was loaded'):
                PA.main(rcv + ['--out', d('XM2'), '--smoke'] + nt)
            with pytest.raises(SystemExit):
                PA.main(rcv + ['--out', d('XM3'), '--smoke'] + [x for x in common if x != '--tiny'])                         # --b0-from
            with pytest.raises(SystemExit):
                PA.main(rcv + ['--out', d('XM4'), '--min-free-mb', str(10 ** 12)] + common)
            mp.setattr(M, 'DATA_IS_FALLBACK', True)
            with pytest.raises(SystemExit):
                PA.main(rcv + ['--out', d('XM5'), '--smoke'] + [x for x in nt if x != '--allow-fallback-data'])
            with pytest.raises(RuntimeError, match='the model was loaded'):
                PA.main(rcv + ['--out', d('XM6'), '--smoke'] + nt)
        assert PA.build_parser().get_default('msg') == 'par/a' and PA.build_parser().get_default('configs') == 'par/a'
        assert PA.build_parser().get_default('smoke') is False and PA.build_parser().get_default('match_from') is None
        s = json.load(open(os.path.join(rc, 'summary.json')))
        ck = torch.load(os.path.join(rc, 'trainable.pt'), map_location='cpu', weights_only=False)
        assert s['job'] == 'recv' and s['arm'] == 'PA-RECV' and s['msg'] == 'par/a' and s['complete'] and s['train_complete'] and s['train']['steps_done'] == 3 and s['train']['history'] is None
        assert s['change']['changed'] > 0 and s['change']['max_abs'] > 0 and s['change']['tensors'] == len(ck['state']) and ck['change'] == s['change']
        assert (ck['job'], ck['role'], ck['seed'], ck['n_agents'], ck['msg']) == ('recv', 'recv', 5, N, 'par/a')
        vs_b0 = PA.state_change(st1, ck['state'])
        assert vs_b0['changed'] == s['change']['changed'] and abs(vs_b0['max_abs'] - s['change']['max_abs']) < 1e-12    # the untrained reader of l7 (= B0) is this job's starting point
        assert s['val_readout']['n'] == 3 and len(s['val_readout']['em_agent']) == N
        tw = s['train_windows']
        assert tw['n'] == N * 6 and tw['empty_rate'] == 0.0 and tw['informed_slots'] == 12 and tw['gate']['tau'] is None     # 3 steps of 2 questions, everybody sends
        assert set(s['scripts_sha']) == set(PA.SCRIPTS) and s['tsend']['role'] == 'tsend' and s['consts']['top_k'] == 2 and s['match'] is None
        assert s['data']['train']['n'] == 8 and s['config']['job'] == 'recv' and s['smoke'] is False and s['reader'] is None and s['pair'] is None and s['consts']['usable'] == 0.9
        with pytest.raises(SystemExit):
            PA.main(['--job', 'recv', '--out', rc, '--msg', 'par/a', '--steps', '3', '--batch', '2'] + ts + trn + common)       # never overwrite
        for bad in (['--msg', 'par/g'], ['--msg', 'par/o']):
            with pytest.raises(SystemExit):
                PA.main(['--job', 'recv', '--out', d('X0'), '--steps', '1', '--batch', '2'] + bad + ts + trn + common)
        with pytest.raises(SystemExit):
            PA.main(['--job', 'recv', '--out', d('X1'), '--msg', 'par/a', '--steps', '1', '--batch', '2'] + ptr + trn + common)   # pointer messages need tsend
        with pytest.raises(SystemExit):
            PA.main(['--job', 'recv', '--out', d('X2'), '--msg', 'par/a', '--steps', '1', '--batch', '2'] + ts + common)           # no --train
        # a job that trains nothing fails: at the end ...
        with pytest.raises(RuntimeError, match='nothing was trained'):
            PA.main(['--job', 'recv', '--out', d('X3'), '--msg', 'par/a', '--steps', '3', '--batch', '2', '--lr-recv', '0', '--val-n', '0'] + ts + trn + common)
        assert not os.path.exists(os.path.join(d('X3'), 'trainable.pt')) and not os.path.exists(os.path.join(d('X3'), 'summary.json'))
        # ... or as soon as the watch looks
        with monkeypatch.context() as mp:
            mp.setattr(PA, 'WATCH_EVERY', 1)
            with pytest.raises(RuntimeError, match='not being trained'):
                PA.main(['--job', 'recv', '--out', d('X4'), '--msg', 'par/a', '--steps', '3', '--batch', '2', '--lr-recv', '0', '--val-n', '0'] + ts + trn + common)
            assert PA.main(['--job', 'recv', '--out', d('PA-RECV-B'), '--msg', 's2/k2', '--steps', '2', '--batch', '2', '--val-n', '0'] + ts + trn + common) == 0   # a real one passes the watch
        sb = json.load(open(os.path.join(d('PA-RECV-B'), 'summary.json')))
        assert sb['train_windows']['empty_rate'] == 0.5 and sb['val_readout'] is None and sb['msg'] == 's2/k2'
        # a reader that stops before USABLE of its steps writes nothing that a later job could use (exit 3); one that stops a little early is kept and says so
        r10 = ['--job', 'recv', '--msg', 'par/a', '--steps', '10', '--batch', '2', '--val-n', '0'] + ts + trn + common
        with monkeypatch.context() as mp:
            mp.setattr(L7, 'train_loop', short_loop(8))
            assert PA.main(r10 + ['--out', d('X4b')]) == 3
            mp.setattr(L7, 'train_loop', short_loop(9))
            assert PA.main(r10 + ['--out', d('PA-RECV-9')]) == 0
        gone = lambda x: not os.path.exists(os.path.join(d(x), 'trainable.pt')) and not os.path.exists(os.path.join(d(x), 'summary.json'))   # noqa: E731
        assert gone('X4b') and '8/10 steps' in json.load(open(os.path.join(d('X4b'), 'INCOMPLETE.json')))['reason']
        s9 = json.load(open(os.path.join(d('PA-RECV-9'), 'summary.json')))
        assert s9['complete'] is False and s9['train_complete'] is False and s9['train']['steps_done'] == 9 and os.path.exists(os.path.join(d('PA-RECV-9'), 'trainable.pt'))
        # a hard deadline during training: exit 3 and nothing to use; during the readout, or any error there: the checkpoint stays
        r2 = ['--job', 'recv', '--msg', 'par/a', '--steps', '2', '--batch', '2'] + ts + trn + common
        with monkeypatch.context() as mp:
            mp.setattr(M, 'check_deadline', late_at(' step 1'))
            assert PA.main(r2 + ['--out', d('X4c'), '--val-n', '0']) == 3
        assert gone('X4c') and os.path.exists(os.path.join(d('X4c'), 'INCOMPLETE.json'))
        with monkeypatch.context() as mp:
            mp.setattr(M, 'check_deadline', late_at('round1 val'))
            assert PA.main(r2 + ['--out', d('X4d'), '--val-n', '3']) == 0

        def bad_r1(*_a, **_k):
            raise ValueError('readout')
        with monkeypatch.context() as mp:
            mp.setattr(L7, 'round1_answers', bad_r1)
            assert PA.main(r2 + ['--out', d('X4e'), '--val-n', '3']) == 0
        for x_ in ('X4d', 'X4e'):
            sx = json.load(open(os.path.join(d(x_), 'summary.json')))
            assert sx['val_readout'] is None and sx['complete'] and os.path.exists(os.path.join(d(x_), 'trainable.pt'))
        # ---- the same hyper-parameters as a reference run
        args = PA.build_parser().parse_args(['--steps', '3', '--batch', '2'] + trn + common)
        m = PA.check_match(args, 'recv', d('L7R3'))
        assert m['sha256'] == sha(os.path.join(d('L7R3'), 'trainable.pt')) and 'steps' in m['keys'] and 'lr_recv' in m['keys']
        for other in (['--steps', '4', '--batch', '2'], ['--steps', '3', '--batch', '2', '--lr-recv', '0.5'], ['--steps', '3', '--batch', '2', '--clip', '2.0'], ['--steps', '3', '--batch', '4'],
                      ['--steps', '3', '--batch', '2', '--weight-decay', '0.1'], ['--steps', '3', '--batch', '2', '--max-new-tokens', '4'], ['--steps', '3', '--batch', '2', '--k-ev', '5']):
            with pytest.raises(SystemExit):
                PA.check_match(PA.build_parser().parse_args(trn + common + other), 'recv', d('L7R3'))     # (the last value of an option wins)
        assert PA.check_match(PA.build_parser().parse_args(trn + common + ['--steps', '3', '--batch', '2', '--lr-verify', '0.5']), 'recv', d('L7R3'))['keys'] == list(PA.MATCH['recv'])   # not a value of recv
        with pytest.raises(SystemExit):
            PA.check_match(args, 'ver', d('L7R3'))                               # not a verifier checkpoint
        with pytest.raises(SystemExit):
            PA.main(['--job', 'recv', '--out', d('X5'), '--msg', 'par/a', '--steps', '4', '--batch', '2', '--match-from', d('L7R3')] + ts + trn + common)
        assert not os.path.exists(os.path.join(d('X5'), 'summary.json'))
        # ---- candidates in two halves
        g1, g2 = d('PA-GEN1'), d('PA-GEN2')
        gen = ['--job', 'gen', '--msg', 'par/a', '--recv-from', rc] + ts + trn + common
        assert PA.main(gen + ['--out', g1, '--row-from', '0', '--row-to', '4']) == 0
        assert PA.main(gen + ['--out', g2, '--row-from', '4']) == 0
        c1, c2 = (os.path.join(g, 'cands_train.json') for g in (g1, g2))
        d1, d2 = json.load(open(c1)), json.load(open(c2))
        assert [x['id'] for x in d1['rows']] == [x['id'] for x in tr[:4]] and [x['id'] for x in d2['rows']] == [x['id'] for x in tr[4:]]
        assert d1['complete'] and d1['recv_from']['sha256'] == sha(os.path.join(rc, 'trainable.pt')) == d2['recv_from']['sha256']
        assert all(len(x['wins']) == N and all(len(w) > 0 for w in x['wins']) for x in d1['rows'] + d2['rows'])                 # everybody sent
        wins_by = {x['id']: x['wins'] for x in d1['rows'] + d2['rows']}
        assert recv_w and all(wins_by[id_][j] == w for (id_, j), w in recv_w.items())                                          # the reader was trained on the windows that gen sends
        s1 = json.load(open(os.path.join(g1, 'summary.json')))
        assert s1['job'] == 'gen' and s1['complete'] and s1['rows'] == dict(row_from=0, row_to=4, n=4, first_id=tr[0]['id'], last_id=tr[3]['id']) and s1['n_rows'] == 4
        assert s1['reader']['sha256'] == sha(os.path.join(rc, 'trainable.pt')) and s1['reader']['msg'] == 'par/a' and s1['match'] is None
        for bad in (['--row-from', '8'], ['--row-from', '4', '--row-to', '2'], ['--row-from', '-1']):
            with pytest.raises(SystemExit):
                PA.main(gen + ['--out', d('X6')] + bad)
        with monkeypatch.context() as mp:                                         # the content and the gate of --msg reach the prompter
            mp.setattr(PA, 'PaPrompter', Spy)
            assert PA.main(['--job', 'gen', '--msg', 's2/k2', '--recv-from', d('PA-RECV-B'), '--out', d('PA-GEN-S2'), '--row-to', '2'] + ts + trn + common) == 0
        assert [(p_.content, p_.gate) for p_ in made] == [('s2', 'k2')]
        targs = [(p_.N, p_.max_ctx, p_.k_ev, p_.sel_layer, p_.ptr_layer) for p_ in made]
        assert targs == [(N, 400, 4, 1, int(TP.PTR_LAYER))]                       # the prompter of the training jobs (the evaluation's is compared below)
        made.clear()
        assert all(sorted(len(w) > 0 for w in x['wins']) == [False, False, True, True] for x in json.load(open(os.path.join(d('PA-GEN-S2'), 'cands_train.json')))['rows'])
        # a gen job that meets its deadline writes the rows it has and says that it is not complete
        real_cd = M.check_deadline

        def late(deadline, what):
            if what == 'gen batch 1':
                raise M.Deadline(what)
            return real_cd(deadline, what)
        gi = d('PA-GEN-INC')
        with monkeypatch.context() as mp:
            mp.setattr(M, 'check_deadline', late)
            assert PA.main(gen + ['--out', gi, '--row-from', '0', '--row-to', '4']) == 3
        si, di = json.load(open(os.path.join(gi, 'INCOMPLETE.json'))), json.load(open(os.path.join(gi, 'cands_train.json')))
        assert si['incomplete'] is True and si['complete'] is False and si['n_rows'] == 2 == len(di['rows']) and di['complete'] is False and not os.path.exists(os.path.join(gi, 'summary.json'))
        # ---- the verifier on both halves
        vr = d('PA-VER')
        ver = ['--job', 'ver', '--msg', 'par/a', '--steps', '2', '--batch', '2'] + ts + trn + common
        seen['loop'].clear()
        with monkeypatch.context() as mp:
            mp.setattr(L7, 'train_loop', spy_loop)
            mp.setattr(L7.Prompter, 'span_prompt', spy_sp)
            mp.setattr(L7, 'train_verifier', spy_tv)
            assert PA.main(ver + ['--out', vr, '--recv-from', rc, '--cands-from', f'{c1},{c2}']) == 0
        assert seen['loop'] == [('verify', 2, None, None, 1e-4)]
        assert vy == [('ver', True, True, True)] and sp_calls and all(c[3] is None for c in sp_calls)
        for ids_, _i, W_, _t in sp_calls:                                         # the verifier reads the windows the candidates were made with
            assert len(W_) == N and all(W_[j][b_] == wins_by[id_][j] for j in range(N) for b_, id_ in enumerate(ids_))
        sp_calls.clear()
        vy.clear()
        sv = json.load(open(os.path.join(vr, 'summary.json')))
        cv = torch.load(os.path.join(vr, 'trainable.pt'), map_location='cpu', weights_only=False)
        assert sv['job'] == 'ver' and sv['steps'] == 2 and sv['change']['changed'] > 0 and [m_['n_rows'] for m_ in sv['cands']] == [4, 4] and sv['train']['rows'] == 8
        assert (cv['job'], cv['role'], cv['msg']) == ('ver', 'verify', 'par/a') and cv['recv_from']['sha256'] == sha(os.path.join(rc, 'trainable.pt'))
        assert sv['smoke'] is False and sv['complete'] and sv['reader']['sha256'] == sha(os.path.join(rc, 'trainable.pt')) and sv['reader']['msg'] == 'par/a'
        ver_st = {k.replace('.verify.', '.recv.'): v for k, v in cv['state'].items()}
        vs_recv = PA.state_change(ck['state'], ver_st)
        assert vs_recv['changed'] == sv['change']['changed'] and abs(vs_recv['max_abs'] - sv['change']['max_abs']) < 1e-12   # it started from the reader
        assert abs(PA.state_change(st1, ver_st)['max_abs'] - sv['change']['max_abs']) > 1e-9                                 # ... not from B0
        # the hyper-parameters of a verifier run
        va_ = lambda extra: PA.build_parser().parse_args(trn + common + extra)   # noqa: E731
        mv = PA.check_match(va_(['--steps', '2', '--batch', '2']), 'ver', vr)
        assert mv['sha256'] == sha(os.path.join(vr, 'trainable.pt')) and mv['keys'] == list(PA.MATCH['ver'])
        assert PA.check_match(va_(['--steps', '2', '--batch', '2', '--lr-recv', '0.5', '--max-new-tokens', '4']), 'ver', vr)                # not values of the verifier
        for other in (['--steps', '3', '--batch', '2'], ['--steps', '2', '--batch', '4'], ['--steps', '2', '--batch', '2', '--lr-verify', '0.5'], ['--steps', '2', '--batch', '2', '--clip', '2.0']):
            with pytest.raises(SystemExit):
                PA.check_match(va_(other), 'ver', vr)
        with pytest.raises(SystemExit):
            PA.check_match(va_(['--steps', '2', '--batch', '2']), 'recv', vr)   # not a reader checkpoint
        inc = os.path.join(td, 'incomplete.json')
        json.dump(dict(d1, complete=False), open(inc, 'w'))
        bseed = os.path.join(td, 'other_seed.json')
        json.dump(dict(d1, seed=6), open(bseed, 'w'))
        bn = os.path.join(td, 'other_n.json')
        json.dump(dict(d1, n_agents=2), open(bn, 'w'))
        for bad_recv, bad_cands in ((d('PA-RECV-B'), f'{c1},{c2}'), (d('PA-RECV-9'), f'{c1},{c2}'), (rc, f'{c1},{c1}'), (rc, f'{inc},{c2}'), (rc, ''), (rc, f'{bseed},{c2}'), (rc, f'{bn},{c2}')):
            with pytest.raises(SystemExit):
                PA.main(ver + ['--out', d('X7'), '--recv-from', bad_recv, '--cands-from', bad_cands])
        tr4 = os.path.join(td, 'train4.jsonl')
        D.write_jsonl(tr4, tr[:4])
        with pytest.raises(SystemExit):                                           # candidate rows that are not in --train
            PA.main([(tr4 if x == paths['train'] else x) for x in ver] + ['--out', d('X7a'), '--recv-from', rc, '--cands-from', f'{c1},{c2}'])
        with pytest.raises(SystemExit):
            PA.main([(tr4 if x == paths['train'] else x) for x in ver] + ['--out', d('X7h'), '--recv-from', rc, '--cands-from', f'{c1},{c2}', '--smoke'])
        with pytest.raises(SystemExit):                                           # no candidate file at all
            PA.main(ver + ['--out', d('X7g'), '--recv-from', rc, '--cands-from', '', '--smoke'])
        # --match-from also compares the seed, N and the training rows
        for other in (['--steps', '2', '--batch', '2', '--seed', '6'], ['--steps', '2', '--batch', '2', '--n-agents', '2']):
            with pytest.raises(SystemExit):
                PA.check_match(va_(other), 'ver', vr)
        with pytest.raises(SystemExit):
            PA.check_match(PA.build_parser().parse_args(['--train', tr4, '--warmup', '1', '--log-every', '1'] + common + ['--steps', '2', '--batch', '2']), 'ver', vr)
        vlim = os.path.join(td, 'ver_limit')
        os.makedirs(vlim)
        torch.save(dict(cv, config=dict(cv['config'], limit_train=5)), os.path.join(vlim, 'trainable.pt'))
        with pytest.raises(SystemExit):
            PA.check_match(va_(['--steps', '2', '--batch', '2']), 'ver', vlim)
        assert mv['steps_planned'] == 2
        # the verifier is trained on all rows of --train, unless the run says that it is not formal
        with pytest.raises(SystemExit):
            PA.main(ver + ['--out', d('X7d'), '--recv-from', rc, '--cands-from', c1])
        assert PA.main(ver + ['--out', d('PA-VER-SMOKE'), '--recv-from', rc, '--cands-from', c1, '--smoke']) == 0
        ssm = json.load(open(os.path.join(d('PA-VER-SMOKE'), 'summary.json')))
        assert ssm['smoke'] is True and ssm['train']['rows'] == 4
        # the budget of a reference verifier, its planned steps included
        v0 = d('PA-VER0')
        ver0 = ver + ['--steps', '0']
        assert PA.main(ver0 + ['--out', v0, '--recv-from', rc, '--cands-from', f'{c1},{c2}']) == 0
        assert PA.main(ver0 + ['--out', d('PA-VER0M'), '--recv-from', rc, '--cands-from', f'{c2},{c1}', '--match-from', v0]) == 0
        sm_ = json.load(open(os.path.join(d('PA-VER0M'), 'summary.json')))
        assert sm_['match']['sha256'] == sha(os.path.join(v0, 'trainable.pt')) and sm_['match']['steps_planned'] == 4 == sm_['train']['steps_done'] and sm_['complete']
        for extra in (['--steps', '2'], ['--cands-from', c1, '--smoke']):          # another budget; the same budget on fewer rows (fewer steps)
            with pytest.raises(SystemExit):
                PA.main(ver0 + ['--out', d('X7e'), '--recv-from', rc, '--cands-from', f'{c1},{c2}', '--match-from', v0] + extra)
        # a verifier that stops before USABLE of its steps: exit 3 and nothing to use
        with monkeypatch.context() as mp:
            mp.setattr(L7, 'train_loop', short_loop(1))
            assert PA.main(ver + ['--out', d('X7f'), '--recv-from', rc, '--cands-from', f'{c1},{c2}']) == 3
        assert gone('X7f') and os.path.exists(os.path.join(d('X7f'), 'INCOMPLETE.json'))
        # a verifier that trains nothing fails, at the end or as soon as the watch looks
        with pytest.raises(RuntimeError, match='nothing was trained'):
            PA.main(ver + ['--out', d('X7b'), '--recv-from', rc, '--cands-from', f'{c1},{c2}', '--lr-verify', '0'])
        with monkeypatch.context() as mp:
            mp.setattr(PA, 'WATCH_EVERY', 1)
            with pytest.raises(RuntimeError, match='not being trained'):
                PA.main(ver + ['--out', d('X7c'), '--recv-from', rc, '--cands-from', f'{c1},{c2}', '--lr-verify', '0'])
        assert not os.path.exists(os.path.join(d('X7b'), 'trainable.pt')) and not os.path.exists(os.path.join(d('X7c'), 'trainable.pt'))
        # ---- eval: l8_pf.main with the gates of this file
        monkeypatch.setattr(PA, 'PaPrompter', Spy)
        ckp = ['--recv-from', rc, '--verify-from', vr] + ts
        ev = d('PA-EVAL')
        cfgs = ['par/a', 'par/k2', 'par/n', 's2/a', 'par/o']
        with monkeypatch.context() as mp:
            mp.setattr(L7, 'eval_belief', spy_eb)
            assert PA.main(['--job', 'eval', '--out', ev, '--configs', ','.join(cfgs)] + ckp + common) == 0
        assert len(vy) == 2 * len(cfgs) and all(v == ('eval', True, True, True) for v in vy)
        vy.clear()
        assert len(made) == len(cfgs) and all((p.N, p.max_ctx, p.k_ev, p.sel_layer, p.ptr_layer) == targs[0] for p in made)    # the prompter of the training jobs
        assert PF.PfPrompter is real_PF and PF.GATES == ('g', 'gp', 'o') and PF.SCRIPTS[0] == 'l8_pf.py'          # put back
        se = json.load(open(os.path.join(ev, 'summary.json')))
        assert se['job'] == 'pf' and se['complete'] and se['configs'] == cfgs and se['gate_fit'] is None and set(se['scripts_sha']) == set(PA.SCRIPTS)
        assert se['recv']['sha256'] == sha(os.path.join(rc, 'trainable.pt')) and se['verify']['sha256'] == sha(os.path.join(vr, 'trainable.pt'))
        assert [(p.content, p.gate) for p in made] == [tuple(c.split('/')) for c in cfgs] and all(p.tau is None for p in made)
        by = {r['id']: r for r in va + fr}
        for sp, rs in (('val', va), ('fresh', fr)):
            full = {x['id']: [y['text'] for y in x['sent']] for x in json.load(open(os.path.join(ev, f'preds_{sp}_par_a.json')))}
            for c in cfgs:
                content, gate = c.split('/')
                recs = json.load(open(os.path.join(ev, f'preds_{sp}_{content}_{gate}.json')))
                w = se[sp][c]['windows']
                assert [x['id'] for x in recs] == [r['id'] for r in rs] and w['n'] == N * len(rs) and w['second_informed'] == 0 == w['second_uninformed']
                assert w['empty_rate'] == dict(a=0.0, n=1.0, k2=0.5, o=0.5)[gate]
                for x in recs:
                    lps = [y['none_logp'] for y in x['sent']]
                    order = sorted(range(N), key=lambda j: (lps[j], j))
                    want = dict(a=[False] * N, n=[True] * N, k2=[j not in order[:2] for j in range(N)], o=[i not in by[x['id']]['gold_shards'] for i in range(N)])[gate]
                    assert [y['silent'] for y in x['sent']] == want == [y['silent1'] for y in x['sent']] and all((y['n_tok'] == 0) == y['silent'] for y in x['sent'])
                    if content == 'par':
                        assert [y['text'] for y in x['sent']] == full[x['id']]     # the content does not depend on the gate
        assert se['val']['par/n']['round1']['em_agent'] is not None
        # the gates of l8_pf through this file are l8_pf itself: the same records
        e2, e3 = d('PA-EVAL2'), d('PF-EVAL')
        old = ['--configs', 'par/gp,par/o,s2/g', '--train', paths['train'], '--select-n', '5'] + ckp + common
        assert PA.main(['--job', 'eval', '--out', e2] + old) == 0 and PF.main(['--out', e3] + old) == 0
        for sp in ('val', 'fresh'):
            for c in ('par_gp', 'par_o', 's2_g'):
                assert json.load(open(os.path.join(e2, f'preds_{sp}_{c}.json'))) == json.load(open(os.path.join(e3, f'preds_{sp}_{c}.json')))
        assert json.load(open(os.path.join(e2, f'preds_val_par_o.json'))) == json.load(open(os.path.join(ev, f'preds_val_par_o.json')))
        with pytest.raises(SystemExit):
            PA.main(['--job', 'eval', '--out', d('X8'), '--configs', 'par/k3'] + ckp + common)
        assert PF.PfPrompter is real_PF and PF.GATES == ('g', 'gp', 'o') and PF.SCRIPTS[0] == 'l8_pf.py'          # put back after an error too
        with pytest.raises(SystemExit):
            PA.main(['--job', 'eval', '--out', d('X8'), '--configs', 'par/a', '--msg', 'par/a'] + ckp + common)     # l8_pf's own arguments only
        # ---- arm RK: the D8-97 windows, really trained
        hf = ['--hf-cache', os.path.join(td, 'no-cache')]
        rk, gk_, vk, ek = d('RK-RECV'), d('RK-GEN'), d('RK-VER'), d('RK-EVAL')
        assert PA.main(['--job', 'recv', '--out', rk, '--msg', 'k32', '--steps', '3', '--batch', '2', '--val-n', '2'] + hf + trn + common) == 0
        sk = json.load(open(os.path.join(rk, 'summary.json')))
        assert sk['change']['changed'] > 0 and sk['train_windows'] is None and sk['tsend'] is None and sk['msg'] == 'k32' and sk['val_readout']['n'] == 2
        assert PA.main(['--job', 'gen', '--out', gk_, '--msg', 'k32', '--recv-from', rk] + hf + trn + common) == 0
        ck_ = os.path.join(gk_, 'cands_train.json')
        assert all(len(w) == 4 for x in json.load(open(ck_))['rows'] for w in x['wins'])                           # --k-ev 4 tokens per window
        assert PA.main(['--job', 'ver', '--out', vk, '--msg', 'k32', '--steps', '2', '--batch', '2', '--recv-from', rk, '--cands-from', ck_] + hf + trn + common) == 0
        with monkeypatch.context() as mp:
            mp.setattr(L7, 'eval_belief', spy_eb)
            assert PA.main(['--job', 'evalk', '--out', ek, '--msg', 'k32', '--recv-from', rk, '--verify-from', vk] + hf + common) == 0
        assert len(vy) == 2 and all(v == ('eval', True, True, True) for v in vy)
        sk = json.load(open(os.path.join(ek, 'summary.json')))
        assert sk['job'] == 'evalk' and sk['complete'] and sk['val']['n'] == len(va) and sk['fresh']['n'] == len(fr) and 'ver_sum' in sk['val']['em_variants']
        pv = json.load(open(os.path.join(ek, 'preds_val.json')))
        assert [x['id'] for x in pv] == [r['id'] for r in va] and abs(sk['val']['em'] - 100.0 * sum(x['ok']['ver_sum'] for x in pv) / len(pv)) < 1e-9
        with pytest.raises(SystemExit):
            PA.main(['--job', 'evalk', '--out', d('X9'), '--msg', 'par/a', '--recv-from', rk, '--verify-from', vk] + ts + common)
        with pytest.raises(SystemExit):
            PA.main(['--job', 'evalk', '--out', d('X9'), '--msg', 'k32', '--recv-from', rk] + hf + common)             # no verifier
        assert sk['pair'] == PA.check_pair(rk, vk, 'k32') and sk['reader']['msg'] == 'k32'
        # ---- what ties the jobs of one arm together, checked before a model is loaded

        def fake_ck(name, ck_):
            os.makedirs(d(name))
            torch.save(ck_, os.path.join(d(name), 'trainable.pt'))
            return d(name)
        ckv = torch.load(os.path.join(vk, 'trainable.pt'), map_location='cpu', weights_only=False)
        rs_ = fake_ck('RC-SHORT', dict(ck, train=dict(ck['train'], steps_done=2)))
        vs_ = fake_ck('VR-OF-SHORT', dict(cv, recv_from=dict(cv['recv_from'], sha256=sha(os.path.join(rs_, 'trainable.pt')))))
        vshort = fake_ck('VR-SHORT', dict(cv, train=dict(cv['train'], steps_done=1)))
        vmsg = fake_ck('VR-MSG', dict(cv, msg='par/k2'))
        vkx = fake_ck('VK-OTHER', dict(ckv, recv_from=dict(sha256='0' * 64)))
        rj = fake_ck('RC-JOB', dict(ck, job='ver'))
        vj_of = fake_ck('VR-OF-JOB', dict(cv, recv_from=dict(cv['recv_from'], sha256=sha(os.path.join(rj, 'trainable.pt')))))
        vjob = fake_ck('VR-JOB', dict(cv, job='recv'))
        vkmsg = fake_ck('VK-MSG', dict(ckv, msg='par/a'))
        rcs, vrs = sha(os.path.join(rc, 'trainable.pt')), sha(os.path.join(vr, 'trainable.pt'))
        mr = PA.check_reader(rc, 'par/a')
        assert (mr['sha256'], mr['job'], mr['msg'], mr['made_from'], mr['train']['steps_done']) == (rcs, 'recv', 'par/a', None, 3) and PA.check_reader(rk, 'k32')['msg'] == 'k32'
        for bad in ((rc, 'par/k2'), (rc, 'k32'), (vr, 'par/a'), (rs_, 'par/a'), (d('L7R3'), 'par/a')):
            with pytest.raises(SystemExit):
                PA.check_reader(*bad)
        pr = PA.check_pair(rc, vr)
        assert pr == dict(recv=rcs, verify=vrs, recv_msg='par/a', verify_msg='par/a') and PA.check_pair(rc, vr, 'par/a') == pr and PA.check_pair(rc, vmsg)['verify_msg'] == 'par/k2'
        for bad in ((rc, vr, 'k32'), (rc, vmsg, 'par/a'), (d('PA-RECV-9'), vr, None), (rc, vk, None), (vr, vr, None), (rc, rc, None), (rs_, vs_, None), (rc, vshort, None), (rk, vkx, 'k32'), (rj, vj_of, None), (rc, vjob, None),
                    (rk, vkmsg, 'k32')):
            with pytest.raises(SystemExit):
                PA.check_pair(*bad)
        assert PA.check_pair(rk, vkmsg)['verify_msg'] == 'par/a'
        with monkeypatch.context() as mp:
            mp.setattr(L7, 'build_agent', boom)
            for bad in (['--job', 'gen', '--msg', 'par/k2', '--recv-from', rc] + ts + trn,                       # other messages than the reader's
                        ['--job', 'gen', '--msg', 'par/a', '--recv-from', rs_] + ts + trn,                         # a reader below USABLE
                        ['--job', 'ver', '--msg', 'par/k2', '--steps', '2', '--batch', '2', '--recv-from', rc, '--cands-from', f'{c1},{c2}'] + ts + trn,
                        ['--job', 'evalk', '--msg', 'k32', '--recv-from', rk, '--verify-from', vkx] + hf,          # a verifier of another reader
                        ['--job', 'evalk', '--msg', 'k32', '--recv-from', rc, '--verify-from', vr] + hf,           # a pair of other messages
                        ['--job', 'evalk', '--msg', 'k32', '--recv-from', rk, '--verify-from', vkmsg] + hf,        # a verifier of other messages than its reader's
                        ['--job', 'evalk', '--msg', 'par/a', '--recv-from', rc, '--verify-from', vr] + ts,         # evalk is for the D8-97 windows only
                        ['--job', 'eval', '--configs', 'par/a', '--recv-from', d('PA-RECV-9'), '--verify-from', vr] + ts,
                        ['--job', 'eval', '--configs', 'par/a', '--recv-from', rs_, '--verify-from', vs_] + ts):
                with pytest.raises(SystemExit):
                    PA.main(bad + ['--out', d('XL')] + common)
                assert PF.PfPrompter is real_PF and PF.GATES == ('g', 'gp', 'o')
            with pytest.raises(RuntimeError, match='the model was loaded'):
                PA.main(['--job', 'gen', '--msg', 'par/a', '--recv-from', rc, '--out', d('XL2')] + ts + trn + common)
