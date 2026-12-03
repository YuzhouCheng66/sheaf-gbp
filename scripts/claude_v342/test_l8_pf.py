"""tests of l8_pf.py (D8-98 appendix 34): the content rules, the pairwise factor, the prompter and the tiny CLI"""
import copy
import json
import os
import random
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import l1_data as D  # noqa: E402
import l7_data as L7D  # noqa: E402
import l7_nagents as L7  # noqa: E402
import l8_bsp as BS  # noqa: E402
import l8_ceil as CE  # noqa: E402
import l8_pf as PF  # noqa: E402
import l8_ptr as PT  # noqa: E402
import l8_ssh as SS  # noqa: E402
import test_l7_nagents as T7  # noqa: E402
import test_l8_bsp as TB  # noqa: E402

L7RUNNER = os.path.join(HERE, 'l7_nagents.py')


# ================================================================ pure helpers
def test_choose():
    sc = [0.1, 0.5, 0.5, 0.2, 0.9, 0.05]
    pa = [0, 0, 1, 1, 2, 2]
    assert PF.choose(sc, pa, 's2') == [1, 4]                                     # the two largest; the tie 0.5 / 0.5 goes to the earlier sentence
    assert PF.choose(sc, pa, 's2', only=1) == [2, 3] and PF.choose(sc, pa, 's2', only=2) == [4, 5] and PF.choose(sc, pa, 's2', only=7) == []
    assert PF.choose([0.3, 0.2, 0.1], [0, 0, 0], 's2') == [0, 1] and PF.choose([0.3], [0], 's2') == [0] and PF.choose([], [], 's2') == []
    assert PF.choose([0.1, 0.2, 0.3], [0, 0, 0], 's2', only=0) == [1, 2]
    # par: sums 0.6, 0.7, 0.95 -> paragraph 2, all of it, in document order
    assert PF.choose(sc, pa, 'par') == [4, 5]
    assert PF.choose([0.4, 0.3, 0.6, 0.0], [0, 0, 1, 1], 'par') == [0, 1]         # the sum, not the largest sentence
    assert PF.choose([0.3, 0.3, 0.6, 0.0], [0, 0, 1, 1], 'par') == [0, 1]         # a tie of the sums goes to the earlier paragraph
    assert PF.choose([0.3, 0.3, 0.6, 0.0], [1, 1, 0, 0], 'par') == [2, 3]
    assert PF.choose(sc, pa, 'par', only=0) == [0, 1] and PF.choose(sc, pa, 'par', only=1) == [2, 3] and PF.choose(sc, pa, 'par', only=9) == []
    assert PF.choose([0.1, 0.2, 0.3], [0, 1, 0], 'par') == [0, 2]                 # the sentences of a paragraph need not be adjacent
    assert PF.choose([0.3, 0.3, 0.3, 0.5, 0.1], [0, 0, 0, 1, 0], 'par') == [0, 1, 2, 4]   # every sentence of the best paragraph, not its two largest
    assert PF.choose([0.1, 0.2, 0.3, 0.9], [0, 0, 0, 1], 'par', only=0) == [0, 1, 2]   # every sentence of the named paragraph, not its two largest
    # a sentence without a paragraph belongs to none; when no sentence has one: the rule s2
    assert PF.choose([9.0, 0.1, 0.2], [-1, 0, 0], 'par') == [1, 2] and PF.choose([9.0, 0.1, 0.2], [-1, -1, -1], 'par') == [0, 2]
    assert PF.choose([9.0, 0.1, 0.2], [-1, 0, 0], 's2') == [0, 2]
    with pytest.raises(ValueError):
        PF.choose(sc, pa, 's3')
    assert (PF.SENT_M, PF.CAP, PF.MIN_TITLE, PF.CONTENTS, PF.GATES) == (2, dict(s2=128, par=192), 4, ('s2', 'par'), ('g', 'gp', 'o'))


def test_heard_and_pair():
    w = ' Title: Alpha Beta\n The film was made by Gamma Delta. It won.\nTitle: Other One\n Second line here.'
    assert PF.heard_text(w) == L7.norm('The film was made by Gamma Delta. It won. Second line here.')
    assert 'alpha beta' not in PF.heard_text(w) and 'other one' not in PF.heard_text(w) and 'gamma delta' in PF.heard_text(w)
    assert PF.heard_text('no title line at all') == 'no title line at all' and PF.heard_text('') == ''
    assert PF.heard_text('a sentence about the Title: of a book') == L7.norm('a sentence about the Title: of a book')      # only a line that BEGINS with it
    h = [PF.heard_text(w)]
    titles = ['Nothing Here', 'Gamma Delta', 'It Won']
    assert PF.pair_paragraph(titles, h, {0, 1, 2}) == 1                          # the first in shard order
    assert PF.pair_paragraph(titles, h, {0, 2}) == 2                             # paragraph 1 has no located sentences
    assert PF.pair_paragraph(titles, h, {0}) is None and PF.pair_paragraph(titles, [], {0, 1, 2}) is None
    assert PF.pair_paragraph(['GAMMA,  delta!'], h, {0}) == 0                    # normalised
    assert PF.pair_paragraph(['Alpha Beta'], h, {0}) is None                     # a title line of the sender is not heard
    assert PF.pair_paragraph(['Epsilon'], ['x', PF.heard_text('about epsilon here')], {0}) == 0     # any of the heard texts
    # the length limit is on the normalised title: 'won' (3) never matches, 'film' (4) does, 'The Won' normalises to 3 characters
    assert PF.pair_paragraph(['won'], h, {0}) is None and PF.pair_paragraph(['film'], h, {0}) == 0 and PF.pair_paragraph(['The Won'], h, {0}) is None
    assert PF.pair_paragraph(['It'], h, {0}) is None and PF.pair_paragraph(['made'], h, {0}) == 0


def test_holder_class():
    z = TB.sup_row()
    z['question'] = 'who received the list of awards and nominations received by christopher nolan ?'
    assert PF.holder_class(z, 0) == 'direct' and PF.holder_class(z, 1) == 'other'
    z2 = copy.deepcopy(z)
    z2['question'] = 'when did he die ?'
    assert PF.holder_class(z2, 0) == 'other' and PF.holder_class(z2, 1) == 'other'
    z2['shards'][0][0][1][1] = ' He made Second in London.'                      # the gold paragraph of holder 0 names the title of holder 1's
    assert PF.holder_class(z2, 1) == 'second' and PF.holder_class(z2, 0) == 'other'
    z3 = copy.deepcopy(z2)
    z3['shards'][0][0][1][1] = ' He was born.'
    z3['shards'][0][1][1][0] = ' She made Second in Paris.'                      # ... a paragraph of that shard that is NOT gold does not count
    assert PF.holder_class(z3, 1) == 'other'
    z4 = copy.deepcopy(z2)
    z4['question'] = 'what is second ?'                                          # in the question: direct wins over second
    assert PF.holder_class(z4, 1) == 'direct'
    r = T7.rows_for(1, 4)[0]
    for i in range(4):
        assert (PF.holder_class(r, i) is None) == (i not in BS.holders(r))


def test_parser_and_configs():
    a = PF.build_parser().parse_args([])
    assert (a.ptr_layer, a.sel_layer, a.k_ev, a.max_ctx_tokens, a.configs, a.splits, a.select_n, a.train) == (16, 18, 32, 900, 'par/gp', 'val,fresh', 150, None)
    assert PF.parse_configs('par/gp, s2/g') == [('par', 'gp'), ('s2', 'g')]
    for bad in ('', 'par', 'par/a', 's2t/g', 'par/gp,par/gp', 'par/g/p'):
        with pytest.raises(SystemExit):
            PF.parse_configs(bad)


# ================================================================ the prompter on controlled features
LAYER, NL, NH = 1, 2, 2


def feats(ag, ex, j, scores, lp, short=False, cut=None, nospan=False, nopara=()):
    """the dict l8_ssh.sent_features returns for slot (ex, j): one span per raw sentence; `scores` at layer LAYER (the other layer holds the
    reversed order); cut = (paragraph, sentence index): that sentence is cut in half (a shortened prompt)"""
    spans, para, ids = [], [], []
    for p, (_t, ss) in enumerate(ex['shards'][j]):
        for k, s in enumerate(ss):
            text = s[:len(s) // 2] if cut == (p, k) else s
            t = ag.ids(text)
            spans.append((len(ids), len(ids) + len(t), text))
            ids += t
            para.append(-1 if (p, k) in nopara else p)
    assert len(scores) == len(spans), (len(scores), len(spans))
    mass = np.zeros((len(spans), NL * NH), np.float32)
    sc = np.asarray(scores, np.float32)
    mass[:, LAYER * NH:(LAYER + 1) * NH] = sc[:, None] * np.asarray([0.5, 1.5], np.float32)[None]
    mass[:, 0:NH] = (sc.max() - sc)[:, None]                                 # the wrong layer prefers the opposite
    return dict(ids=ids, nb=0, n_doc=len(ids), shortened=bool(short), spans=(None if nospan else spans), para=([] if nospan else para), mass=(None if nospan else mass),
                ntok=([] if nospan else [b - a for a, b, _t in spans]), none_logp=lp, argmax_none=bool(lp > -0.7), n_layers=NL, n_heads=NH)


def fake_features(ctrl, calls):
    def f(ag, exs, j, max_ctx, sub_batch=None):
        calls.append((tuple(ex['id'] for ex in exs), j, max_ctx))
        return [ctrl[(ex['id'], j)] for ex in exs]
    return f


def set_sentence(r, i, p, k, new):
    """replace sentence k of paragraph p of shard i everywhere in the row"""
    old = r['shards'][i][p][1][k]
    title = r['shards'][i][p][0]
    r['shards'][i][p][1][k] = new
    r['sup'][i] = [(new if s == old else s) for s in r['sup'][i]]
    for q in r['all_paragraphs']:
        if q[0] == title:
            q[1][:] = [(new if s == old else s) for s in q[1]]


def scene():
    """one 4-agent row: holder h0's supporting sentence names the title of holder h1's gold paragraph (a bridge); -> (row, h0, h1, u0, u1,
    index of the gold paragraph of every holder, sentence index of the supporting sentence in it)"""
    r = copy.deepcopy(T7.rows_for(1, 4)[0])
    h0, h1 = BS.holders(r)
    u0, u1 = [i for i in range(4) if i not in (h0, h1)]
    gp, gk = {}, {}
    for g in CE.gold_info(r):
        i = g['shard']
        gp[i] = [t for t, _s in r['shards'][i]].index(g['title'])
        gk[i] = r['shards'][i][gp[i]][1].index(r['sup'][i][0])
    set_sentence(r, h0, gp[h0], gk[h0], f"it was made by the {r['shards'][h1][gp[h1]][0]} group .")
    assert BS.holders(r) == [h0, h1] and CE.gold_info(r)
    return r, h0, h1, u0, u1, gp, gk


def n_sent(r, i):
    return sum(len(ss) for _t, ss in r['shards'][i])


def flat_index(r, i, p, k):
    return sum(len(ss) for _t, ss in r['shards'][i][:p]) + k


def onehot(r, i, hot, base=0.01):
    """scores of the sentences of shard i: `hot` = {(paragraph, sentence): score}, the rest `base`"""
    out = [base] * n_sent(r, i)
    for (p, k), v in hot.items():
        out[flat_index(r, i, p, k)] = v
    return out


def test_prompter(monkeypatch):
    r, h0, h1, u0, u1, gp, gk = scene()
    ag = TB.FakeAg()
    tau = -1.0
    sup = lambda i: r['shards'][i][gp[i]][1][gk[i]]                               # noqa: E731
    other_k = lambda i: 1 - gk[i]                                                # noqa: E731  (every tiny paragraph has two sentences)
    ctrl = {
        # h0: confident; its largest sentence is its supporting sentence (which names h1's title), the second largest sits in another paragraph
        (r['id'], h0): feats(ag, r, h0, onehot(r, h0, {(gp[h0], gk[h0]): 0.6, ((gp[h0] + 1) % len(r['shards'][h0]), 0): 0.3}), -3.0),
        # h1: the second hop, silent under g (lp > tau); the mass prefers a paragraph that is NOT gold
        (r['id'], h1): feats(ag, r, h1, onehot(r, h1, {((gp[h1] + 1) % len(r['shards'][h1]), 1): 0.5, (gp[h1], gk[h1]): 0.2, (gp[h1], other_k(h1)): 0.1}), -0.5),
        # u0: lp exactly tau: g does not fire (a non-holder that speaks)
        (r['id'], u0): feats(ag, r, u0, onehot(r, u0, {(0, 0): 0.4, (1, 1): 0.35}), -1.0),
        # u1: silent
        (r['id'], u1): feats(ag, r, u1, onehot(r, u1, {(0, 1): 0.9}), -0.2),
    }
    calls = []
    monkeypatch.setattr(SS, 'sent_features', fake_features(ctrl, calls))

    def boom(*_a, **_k):
        raise AssertionError('the fallback pointer was called')
    monkeypatch.setattr(PT, 'pointer_windows', boom)
    for bad in (('s3', 'g'), ('par', 'a'), ('s2t', 'g')):
        with pytest.raises(ValueError):
            PF.PfPrompter(ag, 4, 400, 4, 0, LAYER, bad[0], bad[1], tau=tau)
    for gate in ('g', 'gp'):
        with pytest.raises(ValueError):
            PF.PfPrompter(ag, 4, 400, 4, 0, LAYER, 'par', gate)                   # no tau
    title = lambda i, p: r['shards'][i][p][0]                                    # noqa: E731

    def want_text(i, content, only=None):
        """the window of agent i written out by hand"""
        f = ctrl[(r['id'], i)]
        sc = [float(x) for x in f['mass'][:, LAYER * NH:(LAYER + 1) * NH].mean(1)]
        flat = [(p, s) for p, (_t, ss) in enumerate(r['shards'][i]) for s in ss]
        if content == 's2':
            cand = [x for x in range(len(flat)) if only is None or flat[x][0] == only]
            idx = sorted(sorted(cand, key=lambda x: (-sc[x], x))[:2])
        else:
            if only is None:
                sums = {}
                for x, (p, _s) in enumerate(flat):
                    sums[p] = sums.get(p, 0.0) + sc[x]
                only = min(sums, key=lambda p: (-sums[p], p))
            idx = [x for x in range(len(flat)) if flat[x][0] == only]
        lines, last = [], None
        for x in idx:
            p, s = flat[x]
            if p != last:
                lines.append(f'Title: {title(i, p)}')
                lines.append(s)
                last = p
            else:
                lines[-1] += ' ' + s
        return ' ' + '\n'.join(lines), idx

    for content in PF.CONTENTS:
        for gate in PF.GATES:
            calls.clear()
            P = PF.PfPrompter(ag, 4, 400, 4, 0, LAYER, content, gate, tau=(None if gate == 'o' else tau))
            w2 = P.windows([r], u1, 'val/x')                                     # asking for ONE agent makes the windows of all four
            assert sorted(calls) == [((r['id'],), j, 400) for j in range(4)]
            W = P.all_windows([r], 'val/x')
            assert len(calls) == 4 and W[u1] == w2                               # cached: no second sender pass
            silent1 = {h1, u1} if gate != 'o' else {u0, u1}
            second = {h1} if gate == 'gp' else set()                             # h0's sentence names h1's title; nobody names a title of u1
            for i in range(4):
                s = P.slots[('val/x', r['id'], i)]
                only = gp[h1] if i in second else None
                text, idx = want_text(i, content, only)
                full = ag.ids(text)
                assert s['informed'] == (i in (h0, h1)) and s['silent1'] == (i in silent1) and s['second'] == (i in second) and s['silent'] == (i in silent1 - second)
                assert s['pair_para'] == (gp[h1] if i in second else None) and s['form'] == 'titled' and not s['capped'] and not s['shortened']
                assert W[i][0] == ([] if s['silent'] else full) and s['n_tok'] == len(W[i][0]) and s['n_sent'] == len(idx)
                assert s['text'] == ag.tok.decode(full) and s['text']                # the content is kept when the gate silences
                assert s['none_logp'] == ctrl[(r['id'], i)]['none_logp'] and s['cls'] == (PF.holder_class(r, i) if i in (h0, h1) else None)
                if content == 'par':
                    assert s['n_sent'] == 2 and s['text'].count('Title:') == 1
            s0, s1 = P.slots[('val/x', r['id'], h0)], P.slots[('val/x', r['id'], h1)]
            assert (s0['sup_n'], s0['sup_hit']) == (1, 1) and s0['cls'] == 'other' and s1['cls'] == 'second'
            # h1 alone points at the wrong paragraph; the factor sends it to the gold one
            if gate == 'gp':
                assert (s1['sup_n'], s1['sup_hit']) == (1, 1)
            elif content == 'par':
                assert (s1['sup_n'], s1['sup_hit']) == (1, 0)
            else:
                assert (s1['sup_n'], s1['sup_hit']) == (1, 1) and s1['text'].count('Title:') == 2     # the two largest sentences sit in two paragraphs
            st = P.window_stats('val/x', [r])
            assert st['n'] == 4 and st['informed_slots'] == 2 and st['second_informed'] == len(second) and st['second_uninformed'] == 0 and st['questions_changed'] == int(bool(second))
            assert st['silent1_given_informed'] == 50.0 * len(silent1 & {h0, h1}) and st['silent1_given_uninformed'] == 50.0 * len(silent1 & {u0, u1})
            assert st['silent_given_informed'] == 50.0 * len((silent1 - second) & {h0, h1}) and st['silent_given_uninformed'] == 50.0 * len(silent1 & {u0, u1})
            assert st['by_class']['second'] == dict(n=1, silent1=(0.0 if gate == 'o' else 100.0), silent=(100.0 if gate == 'g' else 0.0), all_sup_sent=(0.0 if (gate == 'g' or (gate == 'o' and content == 'par')) else 100.0))
            assert st['by_class']['other']['n'] == 1 and st['by_class']['direct'] == dict(n=0, silent1=None, silent=None, all_sup_sent=None)
            assert st['questions_all_sup_sent'] == (100.0 if (gate == 'gp' or (gate == 'o' and content == 's2')) else 0.0)
            assert st['forms'] == dict(titled=4, untitled=0, fallback=0) and st['capped'] == 0 and st['shortened'] == 0
            assert st['forms_sent']['titled'] == 4 - len(silent1 - second)
            h1_sent = gate == 'gp' or (gate == 'o' and content == 's2')         # h1 speaks AND its supporting sentence is in what it sends
            h1_in = gate == 'gp' or content == 's2'                              # ... is in its window, sent or not
            assert st['empty_rate'] == len(silent1 - second) / 4 and st['sentences_mean_nonempty'] == 2.0
            assert st['informed_all_sup_sent'] == 50.0 * (1 + int(h1_sent)) and st['informed_any_sup_in_window'] == 50.0 * (1 + int(h1_in)) == st['informed_all_sup_in_window']
            g = st['gate']
            assert g['n'] == 4 and (g['tau'] == tau if gate != 'o' else g['tau'] is None) and g['fired_given_informed'] == len(silent1 & {h0, h1}) / 2
            lens = [P.slots[('val/x', r['id'], i)]['n_tok'] for i in range(4) if i not in silent1 - second]
            assert abs(st['tokens_mean_nonempty'] - sum(lens) / len(lens)) < 1e-9 and min(lens) > 0
            P.reset()
            assert P.slots == {} and P.g_score == []
    with pytest.raises(ValueError):
        PF.PfPrompter(ag, 4, 400, 4, 0, LAYER, 'par', 'o').windows([dict(r, id=None)], 0, 't')

    def run(c, content='par', gate='gp', row=r):
        monkeypatch.setattr(SS, 'sent_features', fake_features(c, calls))
        P = PF.PfPrompter(ag, 4, 400, 4, 0, LAYER, content, gate, tau=(None if gate == 'o' else tau))
        W = P.all_windows([row], 't')
        return P, W, [P.slots[('t', row['id'], i)] for i in range(4)]

    # only what was SENT is heard: h0 silent -> nobody names h1's title any more
    c2 = dict(ctrl)
    c2[(r['id'], h0)] = dict(ctrl[(r['id'], h0)], none_logp=-0.9)
    _P, W, sl = run(c2)
    assert sl[h0]['silent'] and sl[h1]['silent'] and not sl[h1]['second'] and W[h0][0] == [] and W[h1][0] == []
    # ONE sweep: u1's title is named only by the window h1 sends in the sweep -> u1 stays silent
    r3 = copy.deepcopy(r)
    set_sentence(r3, h1, gp[h1], other_k(h1), f"see also {r3['shards'][u1][0][0]} here .")
    c3 = {(r3['id'], i): feats(ag, r3, i, [float(x) for x in ctrl[(r['id'], i)]['mass'][:, LAYER * NH:(LAYER + 1) * NH].mean(1)], ctrl[(r['id'], i)]['none_logp']) for i in range(4)}
    _P, W, sl = run(c3, row=r3)
    assert sl[h1]['second'] and r3['shards'][u1][0][0] in sl[h1]['text'] and sl[u1]['silent'] and not sl[u1]['second']
    # ... but when h1 speaks under g itself, u1 hears it: a non-holder that the factor opens (the cost side)
    c3b = dict(c3)
    c3b[(r3['id'], h1)] = feats(ag, r3, h1, onehot(r3, h1, {(gp[h1], other_k(h1)): 0.5}), -2.0)
    P, W, sl = run(c3b, row=r3)
    assert not sl[h1]['second'] and not sl[h1]['silent'] and sl[u1]['second'] and not sl[u1]['silent'] and sl[u1]['pair_para'] == 0 and W[u1][0]
    st = P.window_stats('t', [r3])
    assert (st['second_informed'], st['second_uninformed'], st['questions_changed']) == (0, 1, 1) and st['silent_given_uninformed'] == 0.0 and st['silent1_given_uninformed'] == 50.0
    assert sl[u1]['text'] == ag.tok.decode(ag.ids(BS.titled(r3, u1, [(0, s) for s in r3['shards'][u1][0][1]])))
    # s2 in the sweep: the two largest sentences OF THAT PARAGRAPH (here it has exactly two)
    _P, W, sl = run(c3b, content='s2', row=r3)
    assert sl[u1]['second'] and sl[u1]['n_sent'] == 2 and sl[u1]['text'].count('Title:') == 1
    # the sweep sends the content rule of the run: of a named paragraph with THREE sentences, par sends all of it, s2 its two largest
    r7 = copy.deepcopy(r)
    r7['shards'][h1][gp[h1]][1].append(' a third line .')
    for q in r7['all_paragraphs']:
        if q[0] == r7['shards'][h1][gp[h1]][0]:
            q[1].append(' a third line .')
    sc7 = onehot(r7, h1, {((gp[h1] + 1) % len(r7['shards'][h1]), 1): 0.5, (gp[h1], 0): 0.05, (gp[h1], 1): 0.2, (gp[h1], 2): 0.3})
    c7x = {(r7['id'], i): (feats(ag, r7, h1, sc7, -0.5) if i == h1 else ctrl[(r['id'], i)]) for i in range(4)}
    for content, want in (('par', [0, 1, 2]), ('s2', [1, 2])):
        _P, W, sl = run(c7x, content=content, row=r7)
        assert sl[h1]['second'] and sl[h1]['n_sent'] == len(want) and sl[h1]['pair_para'] == gp[h1], content
        assert W[h1][0] == ag.ids(BS.titled(r7, h1, [(gp[h1], r7['shards'][h1][gp[h1]][1][k]) for k in want])), content
    # a slot the sweep opens is recorded with the form and the cap of the window it SENDS, not of its first choice
    wrong = (gp[h1] + 1) % len(r['shards'][h1])
    hot = lambda row: onehot(row, h1, {(wrong, 1): 0.5, (gp[h1], gk[h1]): 0.2, (gp[h1], other_k(h1)): 0.1})     # noqa: E731
    c7f = dict(ctrl)
    c7f[(r['id'], h1)] = feats(ag, r, h1, hot(r), -0.5, nopara=[(wrong, 1)])       # its largest sentence has no paragraph: the first choice is untitled
    _P, W, sl = run(c7f, content='s2', gate='g')
    assert sl[h1]['form'] == 'untitled' and sl[h1]['silent']
    _P, W, sl = run(c7f, content='s2')
    assert sl[h1]['second'] and sl[h1]['form'] == 'titled' and W[h1][0] == ag.ids(BS.titled(r, h1, [(gp[h1], x) for x in r['shards'][h1][gp[h1]][1]]))
    r8 = copy.deepcopy(r)
    set_sentence(r8, h1, wrong, 1, ' '.join(['y'] * 220))                        # the paragraph it prefers is longer than the cap
    c8f = {(r8['id'], i): (feats(ag, r8, h1, hot(r8), -0.5) if i == h1 else ctrl[(r['id'], i)]) for i in range(4)}
    _P, W, sl = run(c8f, content='par', gate='g', row=r8)
    assert sl[h1]['capped'] and sl[h1]['silent']
    P8, W, sl = run(c8f, content='par', row=r8)
    assert sl[h1]['second'] and not sl[h1]['capped'] and 0 < sl[h1]['n_tok'] < PF.CAP['par'] and P8.window_stats('t', [r8])['capped'] == 0
    # a named paragraph without located sentences cannot be sent: the NEXT named paragraph is
    r9 = copy.deepcopy(r)
    set_sentence(r9, h0, gp[h0], other_k(h0), f"see also {r9['shards'][h1][wrong][0]} here .")     # h0's paragraph now names two titles of h1
    first, later = sorted((gp[h1], wrong))
    c9f = {(r9['id'], i): ctrl[(r['id'], i)] for i in range(4)}
    c9f[(r9['id'], h0)] = feats(ag, r9, h0, onehot(r9, h0, {(gp[h0], gk[h0]): 0.6, ((gp[h0] + 1) % len(r9['shards'][h0]), 0): 0.3}), -3.0)
    c9f[(r9['id'], h1)] = feats(ag, r9, h1, hot(r9), -0.5, nopara=[(first, k) for k in range(len(r9['shards'][h1][first][1]))])
    _P, W, sl = run(c9f, row=r9)
    assert sl[h1]['second'] and sl[h1]['pair_para'] == later and W[h1][0] == ag.ids(BS.titled(r9, h1, [(later, x) for x in r9['shards'][h1][later][1]]))
    # what is heard is the window as SENT: a title that only occurs beyond the cap is not heard
    for n_y, opened in ((250, False), (10, True)):
        r10 = copy.deepcopy(r)
        set_sentence(r10, h0, gp[h0], 0, ' '.join(['y'] * n_y))
        set_sentence(r10, h0, gp[h0], 1, f"it was made by the {r10['shards'][h1][gp[h1]][0]} group .")
        c10 = {(r10['id'], i): (feats(ag, r10, h0, onehot(r10, h0, {(gp[h0], 0): 0.6, (gp[h0], 1): 0.5}), -3.0) if i == h0 else ctrl[(r['id'], i)]) for i in range(4)}
        _P, W, sl = run(c10, row=r10)
        assert sl[h0]['capped'] == (not opened) and not sl[h0]['silent'] and sl[h1]['second'] == opened and sl[h1]['silent'] == (not opened), n_y
    # a title that occurs only in a title LINE of a sent window is not heard
    r4 = copy.deepcopy(r)
    top_u0 = 0                                                                   # u0's window (par): paragraph 0 (sums 0.41 vs 0.36)
    r4['shards'][u1][1][0] = r4['shards'][u0][top_u0][0]                          # u1 has a paragraph with the same title (not a gold one)
    c4 = {(r4['id'], i): ctrl[(r['id'], i)] for i in range(4)}
    _P, W, sl = run(c4, row=r4)
    assert r4['shards'][u0][top_u0][0] in sl[u0]['text'] and not sl[u0]['silent'] and sl[u1]['silent'] and not sl[u1]['second']
    # no located sentences in the named paragraph -> it cannot be sent; the next named paragraph is
    c5 = dict(ctrl)
    f = feats(ag, r, h1, [float(x) for x in ctrl[(r['id'], h1)]['mass'][:, LAYER * NH:(LAYER + 1) * NH].mean(1)], -0.5, nopara=[(gp[h1], 0), (gp[h1], 1)])
    c5[(r['id'], h1)] = f
    _P, W, sl = run(c5)
    assert sl[h1]['silent'] and not sl[h1]['second']
    # the caps: s2 is cut at 128 tokens, par at 192 (exactly the cap is not cut)
    for content, cap in (('s2', 128), ('par', 192)):
        for extra in (0, 1):
            r5 = copy.deepcopy(r)
            p0 = gp[h0]
            base = len(ag.ids(BS.titled(r5, h0, [(p0, 'y'), (p0, r5['shards'][h0][p0][1][1])])))
            long = ' '.join(['y'] * (cap - base + 1 + extra))
            set_sentence(r5, h0, p0, 0, long)
            sc = onehot(r5, h0, {(p0, 0): 0.6, (p0, 1): 0.5})
            c6 = {(r5['id'], i): (feats(ag, r5, i, sc, -3.0) if i == h0 else ctrl[(r['id'], i)]) for i in range(4)}
            _P, W, sl = run(c6, content=content, gate='o', row=r5)
            assert (sl[h0]['capped'], sl[h0]['n_tok'], len(W[h0][0])) == (bool(extra), cap, cap), (content, extra, sl[h0]['n_tok'])
            assert sl[h0]['form'] == 'titled'
    # a titled window that the cap cut is judged on its text: a supporting sentence that lost its end does not count
    for content, cap in (('s2', 128), ('par', 192)):
        r6 = copy.deepcopy(r)
        set_sentence(r6, h0, gp[h0], gk[h0], ' '.join(['y'] * (cap + 5)))
        c6 = {(r6['id'], i): (feats(ag, r6, i, onehot(r6, h0, {(gp[h0], 0): 0.6, (gp[h0], 1): 0.5}), -3.0) if i == h0 else ctrl[(r['id'], i)]) for i in range(4)}
        P6, W, sl = run(c6, content=content, gate='o', row=r6)
        assert sl[h0]['capped'] and sl[h0]['form'] == 'titled' and (sl[h0]['sup_n'], sl[h0]['sup_hit'], sl[h0]['sup_start']) == (1, 0, 1), content
        st6 = P6.window_stats('t', [r6])
        assert st6['informed_all_sup_start_in_window'] == 50.0 * (1 + int(content == 's2')) and st6['informed_all_sup_in_window'] == 50.0 * int(content == 's2'), content
        assert st6['capped'] == 1 == st6['capped_sent']
    # a sentence the shortened prompt cut: s2 sends its tokens without titles (as BSP), par keeps the titled paragraph
    c7 = dict(ctrl)
    c7[(r['id'], h0)] = feats(ag, r, h0, onehot(r, h0, {(gp[h0], gk[h0]): 0.6, (gp[h0], other_k(h0)): 0.3}), -3.0, short=True, cut=(gp[h0], gk[h0]))
    _P, W, sl = run(c7, content='s2', gate='g')
    half = sup(h0)[:len(sup(h0)) // 2]
    a_, b_ = sorted([(gk[h0], half), (other_k(h0), r['shards'][h0][gp[h0]][1][other_k(h0)])])
    assert sl[h0]['form'] == 'untitled' and sl[h0]['shortened'] and W[h0][0] == ag.ids(a_[1]) + ag.ids(b_[1]) and 'Title:' not in sl[h0]['text'] and sl[h0]['sup_hit'] == 0
    P, W, sl = run(c7, content='par', gate='g')
    assert sl[h0]['form'] == 'titled' and sl[h0]['text'].count('Title:') == 1 and sl[h0]['sup_hit'] == 0 and P.window_stats('t', [r])['shortened'] == 1
    # a sentence without a paragraph in the choice: untitled tokens
    c8 = dict(ctrl)
    c8[(r['id'], h0)] = feats(ag, r, h0, onehot(r, h0, {(gp[h0], gk[h0]): 0.6, (gp[h0], other_k(h0)): 0.3}), -3.0, nopara=[(gp[h0], gk[h0])])
    _P, W, sl = run(c8, content='s2', gate='g')
    assert sl[h0]['form'] == 'untitled' and sl[h0]['sup_hit'] == 1               # the text rule finds the whole sentence
    f8 = c8[(r['id'], h0)]
    c8n = dict(c8)
    c8n[(r['id'], h0)] = dict(f8, ids=ag.ids('y y y') + f8['ids'], nb=len(ag.ids('y y y')))    # three tokens before the document
    _P, W2, sl2 = run(c8n, content='s2', gate='g')
    assert sl2[h0]['form'] == 'untitled' and W2[h0][0] == W[h0][0] and W[h0][0]
    # par when NO sentence has a paragraph: the rule s2, and its tokens without a title
    c8b = dict(ctrl)
    c8b[(r['id'], h0)] = feats(ag, r, h0, onehot(r, h0, {(gp[h0], gk[h0]): 0.6, (gp[h0], other_k(h0)): 0.3}), -3.0, nopara=[(p, k) for p, (_t, ss) in enumerate(r['shards'][h0]) for k in range(len(ss))])
    _P, W, sl = run(c8b, content='par', gate='g')
    assert sl[h0]['form'] == 'untitled' and sl[h0]['n_sent'] == 2 and 'Title:' not in sl[h0]['text'] and sl[h0]['sup_hit'] == 1
    assert W[h0][0] == [t for k in (0, 1) for t in ag.ids(r['shards'][h0][gp[h0]][1][k])]
    # no sentence spans: BSP's fallback window, gated, never part of the sweep (h1's title is named by h0)
    pw_calls = []
    fb_text = [' '.join(['w'] * 200)]

    def fake_pw(ag_, exs, j, source, layer, k, max_ctx, sub_batch=None, sent_m=0, span_cache=None):
        pw_calls.append((tuple(e['id'] for e in exs), j, source, layer, k, max_ctx, sent_m, span_cache is not None))
        return [ag.ids(fb_text[0])], [False], dict(texts=[None], none_logp=[lp_fb[0]], shortened=[False])
    monkeypatch.setattr(PT, 'pointer_windows', fake_pw)
    c9 = dict(ctrl)
    c9[(r['id'], h1)] = feats(ag, r, h1, [0.0] * n_sent(r, h1), -0.5, nospan=True)
    for lp, content in ((-0.5, 'par'), (-2.0, 'par'), (-2.0, 's2')):
        lp_fb = [lp]
        pw_calls.clear()
        P, W, sl = run(c9, content=content)
        assert pw_calls == [((r['id'],), h1, 'ptrs', LAYER, PT.SENT_FALLBACK_K * 2, 400, 2, True)]
        assert sl[h1]['form'] == 'fallback' and sl[h1]['silent'] == (lp > tau) and not sl[h1]['second'] and sl[h1]['capped'] and sl[h1]['none_logp'] == lp
        assert W[h1][0] == ([] if lp > tau else ag.ids(' '.join(['w'] * PF.CAP[content])))
        assert P.window_stats('t', [r])['forms'] == dict(titled=3, untitled=0, fallback=1)
        stf = P.window_stats('t', [r])
        assert stf['capped'] == 1 and stf['capped_sent'] == (0 if lp > tau else 1) and stf['forms_sent']['fallback'] == (0 if lp > tau else 1)
    # a fallback window that is SENT is heard like any other window: here it names a title of u1
    fb_text[0] = f"see {r['shards'][u1][0][0]} here"
    lp_fb = [-2.0]
    P, W, sl = run(c9)
    assert sl[h1]['form'] == 'fallback' and not sl[h1]['silent'] and not sl[h1]['second'] and sl[u1]['second'] and sl[u1]['pair_para'] == 0 and W[u1][0]
    # two examples, one of them cached: the order of the batch is kept
    monkeypatch.setattr(PT, 'pointer_windows', boom)
    rb = copy.deepcopy(r)
    rb['id'] = 'second-row'
    cb = dict(ctrl)
    cb.update({('second-row', i): ctrl[(r['id'], i)] for i in range(4)})
    cb[('second-row', h0)] = dict(ctrl[(r['id'], h0)], none_logp=-0.9)             # in the second row h0 is silent
    monkeypatch.setattr(SS, 'sent_features', fake_features(cb, calls))
    P = PF.PfPrompter(ag, 4, 400, 4, 0, LAYER, 'par', 'gp', tau=tau)
    first = P.windows([r], h1, 't')
    calls.clear()
    both = P.windows([rb, r], h1, 't')
    assert calls and all(c[0] == ('second-row',) for c in calls) and both == [[], first[0]] and first[0]
    assert P.window_stats('t', [r, rb])['questions_changed'] == 1


# ================================================================ the tiny CLI
def rows_linked(n, n_agents, seed=5):
    """rows like test_l7_nagents.rows_for whose first sentence of every paragraph names the title of another paragraph of the context"""
    rng = random.Random(seed)
    out = []
    for k in range(n):
        words = list(T7.WORDS)
        rng.shuffle(words)
        ctx = [[f'{w} title', [f'{w} is a {words[(i + 1) % 20]} fact of {words[(i + 3) % 10]} title .', f'the answer here is {w} .']] for i, w in enumerate(words[:10])]
        raw = dict(_id=f'ex{k}', question=f'what is the {words[0]} ?', answer=words[0], type='bridge', level='easy', supporting_facts=[[ctx[0][0], 1], [ctx[1][0], 0]], context=ctx)
        row = D.shard_example(raw, rng)
        assert row is not None
        out.append(L7D.reshard_row(row, n_agents, rng))
    return out


def ref_windows(ag, ex, items, content, gate, tau, layer):
    """the rules of appendix 34 written a second time (every agent has spans in the tiny runs) -> (token ids per agent, second-round flags)"""
    N = len(items)
    hold = sorted(ex['gold_shards'])

    def scores(it):
        H = it['n_heads']
        return [float(v) for v in np.asarray(it['mass'], np.float64)[:, layer * H:(layer + 1) * H].mean(1)]

    def pick(it, only=None):
        sc = scores(it)
        cand = [x for x in range(len(sc)) if only is None or it['para'][x] == only]
        if content == 'par':
            if only is None:
                sums = {}
                for x in cand:
                    sums[it['para'][x]] = sums.get(it['para'][x], 0.0) + sc[x]
                only = min(sums, key=lambda p: (-sums[p], p))
            return [x for x in cand if it['para'][x] == only]
        return sorted(sorted(cand, key=lambda x: (-sc[x], x))[:2])

    def write(j, it, idx):
        lines, last = [], None
        for x in idx:
            p = it['para'][x]
            if p != last:
                lines += [f"Title: {ex['shards'][j][p][0]}", it['spans'][x][2]]
                last = p
            else:
                lines[-1] += ' ' + it['spans'][x][2]
        return [int(t) for t in ag.ids(' ' + '\n'.join(lines))][:PF.CAP[content]]

    ids = [write(j, items[j], pick(items[j])) for j in range(N)]
    quiet = [((j not in hold) if gate == 'o' else (items[j]['none_logp'] > tau)) for j in range(N)]
    second = [False] * N
    if gate == 'gp':
        said = []
        for j in range(N):
            body = ' '.join(ln for ln in ag.tok.decode(ids[j], skip_special_tokens=True).split('\n') if not ln.lstrip().startswith('Title:'))
            said.append(None if quiet[j] else L7.norm(body))
        for j in range(N):
            if not quiet[j]:
                continue
            for p, (title, _ss) in enumerate(ex['shards'][j]):
                t = L7.norm(title)
                if len(t) >= 4 and any(said[k] is not None and k != j and t in said[k] for k in range(N)):
                    ids[j] = write(j, items[j], pick(items[j], p))
                    second[j] = True
                    break
    return [([] if (quiet[j] and not second[j]) else ids[j]) for j in range(N)], second


PTR_LAYER = '0'      # not the --sel-layer (1) of the tiny runs


def test_cli_tiny(monkeypatch):
    N = 4
    made, feats_seen = [], {}
    real_P, real_sf = PF.PfPrompter, SS.sent_features

    class Spy(real_P):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            made.append(self)
            self.sent = []

        def windows(self, batch, i, tag=''):
            out = super().windows(batch, i, tag)
            self.sent.append((tag, i, [ex['id'] for ex in batch], [list(w) for w in out]))
            return out

    def spy_sf(ag, exs, j, max_ctx, **kw):
        items = real_sf(ag, exs, j, max_ctx, **kw)
        for ex, it in zip(exs, items):
            feats_seen.setdefault((ex['id'], j), []).append(it)
        return items

    monkeypatch.setattr(PF, 'PfPrompter', Spy)
    monkeypatch.setattr(SS, 'sent_features', spy_sf)
    with tempfile.TemporaryDirectory() as td:
        rows = rows_linked(15, N)
        tr, va, fr = rows[:6], rows[6:11], rows[11:15]
        for tag, rs in (('v', va), ('f', fr)):
            for r in rs:
                r['id'] += tag
        paths = {}
        for name, rs in (('train', tr), ('val', va), ('fresh', fr)):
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
        ck = ['--tsend-from', ts, '--recv-from', rc, '--verify-from', vr, '--hf-cache', os.path.join(td, 'no-cache'), '--ptr-layer', PTR_LAYER]
        # the calibrated gate needs --train (gp too)
        for c in ('par/gp', 's2/g'):
            with pytest.raises(SystemExit):
                PF.main(['--out', os.path.join(td, 'X'), '--configs', c] + ck + common)
        # a malformed row stops the run before the model is loaded
        bad = copy.deepcopy(va)
        bad[-1]['sup'][BS.holders(bad[-1])[0]] = []
        D.write_jsonl(os.path.join(td, 'bad.jsonl'), bad)

        def boom(*_a, **_k):
            raise RuntimeError('the model was loaded')
        with monkeypatch.context() as mp:
            mp.setattr(L7, 'build_agent', boom)
            with pytest.raises(ValueError):
                PF.main(['--out', os.path.join(td, 'X2'), '--configs', 'par/o'] + ck + [(os.path.join(td, 'bad.jsonl') if c == paths['val'] else c) for c in common])
            with pytest.raises(RuntimeError):
                PF.main(['--out', os.path.join(td, 'X3'), '--configs', 'par/o'] + ck + common)
        out = os.path.join(td, 'PF')
        cfgs = ['s2/g', 's2/gp', 'par/g', 'par/gp', 'par/o', 's2/o']
        assert PF.main(['--out', out, '--configs', ','.join(cfgs), '--train', paths['train'], '--select-n', '5'] + ck + common) == 0
        s = json.load(open(os.path.join(out, 'summary.json')))
        assert s['job'] == 'pf' and s['complete'] and s['configs'] == cfgs and s['splits'] == ['val', 'fresh'] and s['consts'] == dict(sent_m=2, cap=dict(s2=128, par=192), min_title=4)
        assert s['tsend']['role'] == 'tsend' and s['recv']['role'] == 'recv' and s['verify']['role'] == 'verify' and set(s['scripts_sha']) == set(PF.SCRIPTS)
        gf = s['gate_fit']
        assert gf['n_questions'] == 5 and gf['n_slots'] == 5 * N and gf['layer'] == int(PTR_LAYER)
        tau = float(gf['tau'])
        dt = s['data']['train']
        assert (dt['n'], dt['used'], dt['first_id'], dt['last_id']) == (6, 5, tr[0]['id'], tr[4]['id'])
        assert [(p.content, p.gate) for p in made] == [tuple(c.split('/')) for c in cfgs]
        assert all((p.N, p.max_ctx, p.k_ev, p.sel_layer, p.ptr_layer) == (N, 400, 4, 1, int(PTR_LAYER)) for p in made)
        assert all((p.tau == tau) if p.gate != 'o' else (p.tau is None) for p in made)
        by = {r['id']: r for r in va + fr}
        # the features of a slot are the same in every pass (one pass per slot and evaluation: 6 configurations)
        for (qid, j), its in feats_seen.items():
            assert len(its) == len(cfgs) and all(it['spans'] and len(it['spans']) == sum(len(ss) for _t, ss in by[qid]['shards'][j]) for it in its)
            assert all(np.array_equal(it['mass'], its[0]['mass']) and it['none_logp'] == its[0]['none_logp'] and it['para'] == its[0]['para'] for it in its)
        assert set(feats_seen) == {(r['id'], j) for r in va + fr for j in range(N)}
        n_second = n_quiet = n_second_cfg = 0
        for P in made:
            assert {t for t, _i, _ids, _w in P.sent} == {f'val/{P.content}/{P.gate}', f'fresh/{P.content}/{P.gate}'}
            for _tag, i, ids, ws in P.sent:
                for qid, w in zip(ids, ws):
                    want, second = ref_windows(P.ag, by[qid], [feats_seen[(qid, j)][0] for j in range(N)], P.content, P.gate, tau, int(PTR_LAYER))
                    assert w == want[i], (P.content, P.gate, qid, i)
                    n_second += int(second[i])
                    n_second_cfg += int(second[i] and P.gate == 'gp')
                    n_quiet += int(P.gate == 'gp' and not w)
        assert n_second > 0 and n_second == n_second_cfg and n_quiet > 0             # the sweep fired somewhere and left somebody silent
        for sp, rs in (('val', va), ('fresh', fr)):
            assert list(s[sp]) == cfgs
            for c in cfgs:
                v = s[sp][c]
                content, gate = c.split('/')
                recs = json.load(open(os.path.join(out, f'preds_{sp}_{content}_{gate}.json')))
                assert [r['id'] for r in recs] == [r['id'] for r in rs] and v['n'] == len(rs) and v['windows']['n'] == N * len(rs) and v['windows']['informed_slots'] == 2 * len(rs)
                assert abs(v['em'] - 100.0 * sum(r['ok']['ver_sum'] for r in recs) / len(recs)) < 1e-9
                assert v['windows']['gate']['n'] == N * len(rs)                 # this evaluation only (the prompter is reset between splits)
                n2 = 0
                for r in recs:
                    assert len(r['sent']) == N and [x['informed'] for x in r['sent']] == [i in by[r['id']]['gold_shards'] for i in range(N)]
                    assert 'type' in r and r['type'] == by[r['id']].get('type')
                    assert all(x['text'] and (x['n_tok'] == 0) == x['silent'] and x['form'] == 'titled' for x in r['sent'])
                    assert all((not x['second']) or (x['silent1'] and not x['silent'] and x['pair_para'] is not None) for x in r['sent'])
                    assert all(x['silent'] == (x['silent1'] and not x['second']) for x in r['sent'])
                    if gate == 'o':
                        assert [x['silent'] for x in r['sent']] == [i not in by[r['id']]['gold_shards'] for i in range(N)]
                    else:
                        assert [x['silent1'] for x in r['sent']] == [x['none_logp'] > tau for x in r['sent']]
                    if gate != 'gp':
                        assert not any(x['second'] for x in r['sent'])
                    if content == 'par':
                        assert all(x['n_sent'] == 2 and x['text'].lower().replace(' ', '').count('title:') == 1 for x in r['sent'])
                    n2 += sum(x['second'] for x in r['sent'])
                w = v['windows']
                assert w['second_informed'] + w['second_uninformed'] == n2 and w['forms']['titled'] == N * len(rs)
                assert sum(d['n'] for d in w['by_class'].values()) == 2 * len(rs)
                if gate == 'o':
                    assert w['empty_rate'] == 0.5 and w['silent_given_informed'] == 0.0 and w['silent_given_uninformed'] == 100.0
        # s2/g and s2/o are BSP's s2t/g and s2t/o on another code path: the same windows, hence the same records
        out2 = os.path.join(td, 'BSP')
        assert BS.main(['--out', out2, '--configs', 's2t/g,s2t/o', '--train', paths['train'], '--select-n', '5'] + ck + common) == 0
        sb = json.load(open(os.path.join(out2, 'summary.json')))
        assert sb['gate_fit']['tau'] == gf['tau']
        for sp in ('val', 'fresh'):
            for g in ('g', 'o'):
                a = json.load(open(os.path.join(out, f'preds_{sp}_s2_{g}.json')))
                b = json.load(open(os.path.join(out2, f'preds_{sp}_s2t_{g}.json')))
                assert len(a) == len(b) > 0
                for x, y in zip(a, b):
                    x, y = dict(x), dict(y)
                    sx, sy = x.pop('sent'), y.pop('sent')
                    assert x == y
                    for u, v_ in zip(sx, sy):
                        assert all(u[k] == v_[k] for k in ('informed', 'silent', 'form', 'capped', 'n_tok', 'text', 'sup_n', 'sup_hit', 'sup_start', 'argmax_none')) and abs(u['none_logp'] - v_['none_logp']) < 1e-4
                assert s[sp][f's2/{g}']['em_variants'] == sb[sp][f's2t/{g}']['em_variants']
        # --splits val leaves fresh out; no tau without a calibrated gate; never overwrite
        out3 = os.path.join(td, 'PF3')
        assert PF.main(['--out', out3, '--configs', 'par/o', '--splits', 'val'] + ck + common) == 0
        s3 = json.load(open(os.path.join(out3, 'summary.json')))
        assert s3['splits'] == ['val'] and 'fresh' not in s3 and s3['gate_fit'] is None and set(s3['data']) == {'val', 'fresh'} and not os.path.exists(os.path.join(out3, 'preds_fresh_par_o.json'))
        assert json.load(open(os.path.join(out3, 'preds_val_par_o.json'))) == json.load(open(os.path.join(out, 'preds_val_par_o.json')))
        with pytest.raises(SystemExit):
            PF.main(['--out', out3, '--configs', 'par/o', '--splits', 'val'] + ck + common)
