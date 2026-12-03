"""test_l8_bsp.py (Claude, 2026-12-03): CPU tests of BSP (D8-98 appendix 29), the belief pipeline with sentence pointers.
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -B -m pytest scripts/claude_v342/test_l8_bsp.py -q -p no:cacheprovider"""
import copy
import itertools
import json
import os
import sys
import tempfile

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import pytest  # noqa: E402
import l1_data as D  # noqa: E402
import l7_nagents as L7  # noqa: E402
import l8_bptr as BP  # noqa: E402
import l8_bsp as BS  # noqa: E402
import l8_ceil as CE  # noqa: E402
import l8_ptr as PT  # noqa: E402
import test_l7_nagents as T7  # noqa: E402

L7RUNNER = os.path.join(HERE, 'l7_nagents.py')


def test_holders():
    for N in (2, 4):
        for r in T7.rows_for(6, N):
            assert BS.holders(r) == sorted(r['gold_shards']) and len(BS.holders(r)) == 2
            h = BS.holders(r)[0]
            bad = dict(r, sup=[([] if i == h else s) for i, s in enumerate(r['sup'])])
            with pytest.raises(ValueError):
                BS.holders(bad)                                                  # a gold shard without supporting sentences
            other = [i for i in range(N) if i not in r['gold_shards']]
            if other:
                bad = dict(r, sup=[(['x .'] if i == other[0] else s) for i, s in enumerate(r['sup'])])
                with pytest.raises(ValueError):
                    BS.holders(bad)                                              # supporting sentences in a shard that holds no gold paragraph


def test_locate_and_titled():
    for r in T7.rows_for(6, 4):
        for i in range(4):
            flat = [(p, s) for p, (_t, ss) in enumerate(r['shards'][i]) for s in ss]
            for m in (1, 2):
                for combo in itertools.combinations(range(len(flat)), m):
                    picks = [flat[c] for c in combo]
                    text = ' '.join(s for _p, s in picks)
                    assert BS.locate_sentences(r, i, text, 2) == picks
                    if m == 2:
                        assert BS.locate_sentences(r, i, text, 1) is None        # two sentences are not one
                    w = BS.titled(r, i, picks)
                    paras = []
                    for p, s in picks:
                        if p not in paras:
                            paras.append(p)
                    assert w == ' ' + '\n'.join(f"Title: {r['shards'][i][p][0]}\n{' '.join(s for q, s in picks if q == p)}" for p in paras)
                    assert w.count('Title: ') == len(paras) and paras == sorted(paras)
            assert BS.locate_sentences(r, i, flat[0][1] + ' and more', 2) is None
            assert BS.locate_sentences(r, i, flat[1][1] + ' ' + flat[0][1], 2) is None      # not in document order
        # a holder that sends exactly its supporting sentences sends the oracle window of l8_ceil
        for i in BS.holders(r):
            picks = BS.locate_sentences(r, i, ' '.join(r['sup'][i]), 2)
            assert picks is not None and BS.titled(r, i, picks) == CE.oracle_text(r, i, 'tsup')
    # raw sentences with leading spaces (the real data), a sentence that occurs in two paragraphs: the first one in document order
    row = dict(shards=[[['A', [' One fact.', ' Shared.']], ['B', [' Shared.', '', ' Two fact.']]]], id='x')
    assert BS.locate_sentences(row, 0, ' One fact.  Two fact.', 2) == [(0, ' One fact.'), (1, ' Two fact.')]
    assert BS.titled(row, 0, [(0, ' One fact.'), (1, ' Two fact.')]) == ' Title: A\n One fact.\nTitle: B\n Two fact.'
    assert BS.locate_sentences(row, 0, ' Shared.', 2) == [(0, ' Shared.')]
    assert BS.locate_sentences(row, 0, ' Shared.  Shared.', 2) == [(0, ' Shared.'), (1, ' Shared.')]
    assert BS.titled(row, 0, [(0, ' One fact.'), (0, ' Shared.')]) == ' Title: A\n One fact.  Shared.'
    # the same text from two paragraph assignments is counted (review finding 3)
    assert BS.n_assignments(row, 0, ' One fact.  Two fact.', 2) == 1 and BS.n_assignments(row, 0, ' Shared.  Shared.', 2) == 1
    assert BS.n_assignments(row, 0, ' Shared.', 2) == 2 and BS.n_assignments(row, 0, ' One fact.  Shared.', 2) == 2 and BS.n_assignments(row, 0, ' nothing', 2) == 0
    assert BS.n_assignments(row, 0, ' One fact.  Shared.', 1) == 0
    twice = dict(shards=[[['A', [' Dup.', ' Dup.', ' X.']]]], id='y')            # the same sentence twice in ONE paragraph: one assignment
    assert BS.n_assignments(twice, 0, ' Dup.', 2) == 1 and BS.n_assignments(twice, 0, ' Dup.  X.', 2) == 1
    for r in T7.rows_for(3, 4):
        for i in range(4):
            flat = [s for _t, ss in r['shards'][i] for s in ss]
            assert BS.n_assignments(r, i, flat[0], 2) >= 1


def sup_row():
    """two shards, one gold paragraph each; a long title that the supporting sentence repeats, a short supporting sentence, a repeated one"""
    t0 = 'List of awards and nominations received by Christopher Nolan'
    p0 = [t0, [' ' + t0 + ' is a list of his awards.', ' He was born in London in 1970.', ' He died in 2005.']]
    p0b = ['Other', [' She died in 2005 in Paris.', ' He died in 2005.']]
    p1 = ['Second', [' Second fact about something entirely different from the rest of it all.', ' Tail.']]
    return dict(id='z', all_paragraphs=[p0, p0b, p1], gold_title=[t0, 'Second'], gold_shards=[0, 1], shards=[[p0, p0b], [p1]],
                sup=[[p0[1][0], p0[1][2]], [p1[1][0]]])


def test_sup_hits():
    r = T7.rows_for(1, 4)[0]
    i = BS.holders(r)[0]
    s = r['sup'][i][0]
    assert BS.sup_hits(r, i, 'Title: x\n' + s) == ([True], [True]) and BS.sup_hits(r, i, 'something else') == ([False], [False])
    assert BS.sup_hits(r, i, s.upper()) == ([True], [True])                      # normalised
    two = dict(r, sup=[(x + ['zzz yyy .', '  '] if k == i else x) for k, x in enumerate(r['sup'])])
    assert BS.sup_hits(two, i, s) == ([True, False], [True, False])              # a blank supporting sentence is not counted
    assert BS.sup_hits(r, [k for k in range(4) if k not in BS.holders(r)][0], s) == ([], [])
    # the three over-counts of the 40-character rule (review finding 1)
    z = sup_row()
    assert BS.holders(z) == [0, 1]
    s0, s2 = z['sup'][0]
    born = z['shards'][0][0][1][1]
    # 1. a titled window with another sentence of the paragraph: the title line begins like the supporting sentence
    picks = [(0, born)]
    w = BS.titled(z, 0, picks)
    assert BS.sup_hits(z, 0, w, picks) == ([False, False], [True, False])
    assert BS.sup_hits(z, 0, w) == ([False, False], [True, False])               # the whole sentence is not in the text either
    # 2. a token window that holds only the beginning of the supporting sentence
    s1 = z['sup'][1][0]
    assert len(L7.norm(s1)) > 45
    assert BS.sup_hits(z, 1, s1[:46]) == ([False], [True]) and BS.sup_hits(z, 1, s1) == ([True], [True])
    assert BS.sup_hits(z, 1, s1[:30]) == ([False], [False])                      # fewer than 40 characters of it
    # 3. a short supporting sentence inside another sentence; and the same raw sentence picked from another paragraph
    other = z['shards'][0][1][1][0]
    assert BS.sup_hits(z, 0, BS.titled(z, 0, [(1, other)]), [(1, other)]) == ([False, False], [False, True])       # start is the loose text rule
    assert BS.sup_hits(z, 0, other)[0] == [False, True]                          # the text rule cannot tell (token windows only)
    assert BS.sup_hits(z, 0, BS.titled(z, 0, [(1, s2)]), [(1, s2)])[0] == [False, False]      # 'He died in 2005.' of the paragraph that is not gold
    assert BS.sup_hits(z, 0, BS.titled(z, 0, [(0, s0), (0, s2)]), [(0, s0), (0, s2)]) == ([True, True], [True, True])


def test_parser_defaults():
    a = BS.build_parser().parse_args([])
    assert (a.ptr_layer, a.sel_layer, a.k_ev, a.max_ctx_tokens, a.configs, a.splits, a.select_n, a.train) == (16, 18, 32, 900, 's2t/g', 'val,fresh', 150, None)
    assert (BS.K_WIN, BS.SENT_M, BS.WIN_CAP) == (64, 2, 128)


class FakeTok:
    def __init__(self, ag):
        self.ag = ag

    def decode(self, ids, skip_special_tokens=True):
        return ' '.join(self.ag.words[i] for i in ids)


class FakeAg:
    """word-level ids; a newline is its own word so that the title lines survive a round trip up to spacing"""
    bos = None

    def __init__(self):
        self.words, self.index = [], {}
        self.tok = FakeTok(self)

    def ids(self, text):
        out = []
        for w in text.replace('\n', ' \n ').split(' '):
            if w == '':
                continue
            if w not in self.index:
                self.index[w] = len(self.words)
                self.words.append(w)
            out.append(self.index[w])
        return out


def fake_pointer(ctrl, calls):
    def f(ag, exs, j, source, layer, k, max_ctx, sub_batch=None, sent_m=0, span_cache=None):
        calls.append((tuple(ex['id'] for ex in exs), j, source, layer, k, max_ctx, sent_m, span_cache is not None))
        wins, nones, texts, lps = [], [], [], []
        for ex in exs:
            c = ctrl[(ex['id'], j)]
            wins.append(list(c['wins']))
            nones.append(c['none'])
            texts.append(c.get('texts') if sent_m else None)
            lps.append(c['lp'])
        return wins, nones, dict(texts=texts, none_logp=lps, shortened=[bool(ctrl[(ex['id'], j)].get('short')) for ex in exs])
    return f


def test_prompter(monkeypatch):
    r = T7.rows_for(1, 4)[0]
    h0, h1 = BS.holders(r)
    u0, u1 = [i for i in range(4) if i not in (h0, h1)]
    ag = FakeAg()
    first = lambda i: r['shards'][i][0][1][0]                                    # noqa: E731
    ctrl = {
        # holder 0: the pointer picks its supporting sentence and one more; the onset says (none) (an informed sender that n silences)
        (r['id'], h0): dict(wins=ag.ids('raw window of holder zero'), none=True, lp=-0.5,
                            texts=' '.join(s for _t, ss in r['shards'][h0] for s in ss if s in (r['sup'][h0][0], r['shards'][h0][-1][1][-1]))),
        # holder 1: a sentence that is not its supporting sentence
        (r['id'], h1): dict(wins=ag.ids(r['sup'][h1][0]), none=False, lp=-3.0, texts=[s for _t, ss in r['shards'][h1] for s in ss if s != r['sup'][h1][0]][0]),
        # uninformed 0: the sentences cannot be matched (a cut sentence) -> its tokens, untitled; lp exactly tau: g does not fire
        (r['id'], u0): dict(wins=ag.ids(' '.join(['w'] * 200)), none=True, lp=-1.0, texts='half a sent'),
        # uninformed 1: no sentence spans (fallback window)
        (r['id'], u1): dict(wins=ag.ids(first(u1)), none=False, lp=-0.2, texts=None, short=True),
    }
    calls = []
    monkeypatch.setattr(PT, 'pointer_windows', fake_pointer(ctrl, calls))
    with pytest.raises(ValueError):
        BS.BspPrompter(ag, 4, 400, 4, 1, 3, 's3t', 'a')
    with pytest.raises(ValueError):
        BS.BspPrompter(ag, 4, 400, 4, 1, 3, 's2t', 'x')
    with pytest.raises(ValueError):
        BS.BspPrompter(ag, 4, 400, 4, 1, 3, 's2t', 'g')                          # no tau
    want_silent = dict(a=set(), n={h0, u0}, g={h0, u1}, o={u0, u1})              # tau = -1.0: fires when lp > -1.0
    for content in BS.CONTENTS:
        for gate in BS.GATES:
            calls.clear()
            P = BS.BspPrompter(ag, 4, 400, 4, 1, 3, content, gate, tau=(-1.0 if gate == 'g' else None))
            W = P.all_windows([r], 'val/x')
            assert len(calls) == 4 and all(c[0] == (r['id'],) and c[3] == 3 and c[5] == 400 for c in calls)
            if content == 'w64':
                assert all(c[2] == 'ptr' and c[4] == BS.K_WIN and c[6] == 0 for c in calls)
            else:
                assert all(c[2] == 'ptrs' and c[4] == PT.SENT_FALLBACK_K * BS.SENT_M and c[6] == BS.SENT_M and c[7] for c in calls)
            for i in range(4):
                s = P.slots[('val/x', r['id'], i)]
                c = ctrl[(r['id'], i)]
                assert s['informed'] == (i in (h0, h1)) and s['silent'] == (i in want_silent[gate]) and s['argmax_none'] == c['none'] and s['none_logp'] == c['lp']
                if content == 'w64':
                    full, form = list(c['wins']), 'window'
                elif i == h0:
                    full, form = ag.ids(BS.titled(r, i, BS.locate_sentences(r, i, c['texts'], 2))), 'titled'
                    assert ag.tok.decode(full).count('Title:') == len({p for p, _s in BS.locate_sentences(r, i, c['texts'], 2)})
                elif i == h1:
                    full, form = ag.ids(BS.titled(r, i, BS.locate_sentences(r, i, c['texts'], 2))), 'titled'
                elif i == u0:
                    full, form = list(c['wins']), 'untitled'
                else:
                    full, form = list(c['wins']), 'fallback'
                assert s['form'] == form and s['capped'] == (len(full) > BS.WIN_CAP)
                want = [] if s['silent'] else full[:BS.WIN_CAP]
                assert W[i][0] == want and s['n_tok'] == len(want) and s['text'] == ag.tok.decode(full[:BS.WIN_CAP]) and s['text']     # the content is kept when the gate silences
                assert s['shortened'] == (i == u1) and not s['ambiguous'] and s['sup_start'] >= s['sup_hit']
                if i == h0:                                                      # its supporting sentence is in the content whatever the gate does
                    assert (s['sup_n'], s['sup_hit']) == (1, 1 if content == 's2t' else 0)
                elif i == h1:
                    assert (s['sup_n'], s['sup_hit']) == (1, 0 if content == 's2t' else 1)
                else:
                    assert (s['sup_n'], s['sup_hit']) == (0, 0)
            # cached: a second call does not run the pointer again and returns the same windows
            n = len(calls)
            assert P.all_windows([r], 'val/x') == W and len(calls) == n
            st = P.window_stats('val/x', [r])
            assert st['n'] == 4 and st['informed_slots'] == 2 and abs(st['empty_rate'] - len(want_silent[gate]) / 4) < 1e-12
            assert st['silent_given_informed'] == 50.0 * len(want_silent[gate] & {h0, h1}) and st['silent_given_uninformed'] == 50.0 * len(want_silent[gate] & {u0, u1})
            assert st['informed_any_sup_in_window'] == 50.0 and st['informed_all_sup_in_window'] == 50.0
            good = h0 if content == 's2t' else h1                                # the holder whose content has its supporting sentence
            assert st['informed_all_sup_sent'] == (50.0 if good not in want_silent[gate] else 0.0) and st['questions_all_sup_sent'] == 0.0
            assert st['forms'] == (dict(window=4, titled=0, untitled=0, fallback=0) if content == 'w64' else dict(window=0, titled=2, untitled=1, fallback=1))
            assert st['capped'] == 1 and st['capped_sent'] == (0 if u0 in want_silent[gate] else 1) and st['ambiguous'] == 0 and st['shortened'] == 1
            form_of = {h0: 'titled', h1: 'titled', u0: 'untitled', u1: 'fallback'} if content == 's2t' else {i: 'window' for i in range(4)}
            assert st['forms_sent'] == {f: sum(1 for i in range(4) if form_of[i] == f and i not in want_silent[gate]) for f in BS.FORMS}
            lens = [P.slots[('val/x', r['id'], i)]['n_tok'] for i in range(4) if i not in want_silent[gate]]
            assert abs(st['tokens_mean_nonempty'] - sum(lens) / len(lens)) < 1e-9 and min(lens) > 0
            g = st['gate']
            assert g['auroc'] == 0.75 and g['argmax_given_informed'] == 0.5 and g['argmax_given_uninformed'] == 0.5
            assert g['n'] == 4 and g['uninformed_share'] == 0.5 and g['fired_given_informed'] == len(want_silent[gate] & {h0, h1}) / 2 and g['fired_given_uninformed'] == len(want_silent[gate] & {u0, u1}) / 2
            assert (g['tau'] == -1.0) if gate == 'g' else (g['tau'] is None)
            P.reset()
            assert P.slots == {} and P.g_score == []
    # both holders deliver -> the question counts as delivered
    ctrl2 = copy.deepcopy(ctrl)
    ctrl2[(r['id'], h1)]['texts'] = r['sup'][h1][0]
    monkeypatch.setattr(PT, 'pointer_windows', fake_pointer(ctrl2, calls))
    P = BS.BspPrompter(ag, 4, 400, 4, 1, 3, 's2t', 'o')
    P.all_windows([r], 't')
    st = P.window_stats('t', [r])
    assert st['questions_all_sup_sent'] == 100.0 and st['informed_all_sup_sent'] == 100.0
    assert P.slots[('t', r['id'], h1)]['text'].replace(' \n ', '\n') == BS.titled(r, h1, [(p, s) for p, (_t, ss) in enumerate(r['shards'][h1]) for s in ss if s == r['sup'][h1][0]]).strip()
    # ... but not when the gate silences one of them (holder 0 says (none))
    P = BS.BspPrompter(ag, 4, 400, 4, 1, 3, 's2t', 'n')
    P.all_windows([r], 't')
    st = P.window_stats('t', [r])
    assert st['questions_all_sup_sent'] == 0.0 and st['informed_all_sup_in_window'] == 100.0 and st['informed_all_sup_sent'] == 50.0
    # a holder with two supporting sentences of which one is picked: any, not all
    gp = [t for t, _ss in r['shards'][h1]].index([g['title'] for g in CE.gold_info(r) if g['shard'] == h1][0])
    r2 = copy.deepcopy(r)
    r2['shards'][h1][gp][1].append('second supporting sentence here .')
    r2['sup'][h1] = [r['sup'][h1][0], 'second supporting sentence here .']
    P = BS.BspPrompter(ag, 4, 400, 4, 1, 3, 's2t', 'a')
    P.all_windows([r2], 't')
    st = P.window_stats('t', [r2])
    sl = P.slots[('t', r2['id'], h1)]
    assert (sl['sup_n'], sl['sup_hit'], sl['sup_start']) == (2, 1, 1)
    assert st['informed_any_sup_in_window'] == 100.0 and st['informed_all_sup_in_window'] == 50.0 and st['informed_all_sup_sent'] == 50.0 and st['questions_all_sup_sent'] == 0.0
    assert st['informed_all_sup_start_in_window'] == 50.0
    # a sentence that two paragraphs of the shard share: the first paragraph is taken and the slot is counted as ambiguous
    z = sup_row()
    cz = {('z', 0): dict(wins=ag.ids('a b'), none=False, lp=-1.0, texts=z['sup'][0][1]), ('z', 1): dict(wins=ag.ids('a b'), none=False, lp=-1.0, texts=z['sup'][1][0])}
    monkeypatch.setattr(PT, 'pointer_windows', fake_pointer(cz, calls))
    P = BS.BspPrompter(ag, 2, 400, 4, 1, 3, 's2t', 'a')
    P.all_windows([z], 't')
    st = P.window_stats('t', [z])
    s0 = P.slots[('t', 'z', 0)]
    assert s0['ambiguous'] and not P.slots[('t', 'z', 1)]['ambiguous'] and st['ambiguous'] == 1 and (s0['form'], s0['sup_n'], s0['sup_hit']) == ('titled', 2, 1)
    assert s0['text'].startswith('Title: ' + z['shards'][0][0][0])
    # the title line begins like the other supporting sentence: the loose count says both, the strict one says one
    assert s0['sup_start'] == 2 and st['informed_all_sup_start_in_window'] == 100.0 and st['informed_all_sup_in_window'] == 50.0
    # a picked sentence of the paragraph that is not gold which contains the short supporting sentence: not a hit (the text rule would say yes)
    other = z['shards'][0][1][1][0]
    cz2 = dict(cz)
    cz2[('z', 0)] = dict(cz[('z', 0)], texts=other)
    monkeypatch.setattr(PT, 'pointer_windows', fake_pointer(cz2, calls))
    P = BS.BspPrompter(ag, 2, 400, 4, 1, 3, 's2t', 'a')
    P.all_windows([z], 't')
    s0 = P.slots[('t', 'z', 0)]
    assert (s0['form'], s0['ambiguous'], s0['sup_n'], s0['sup_hit'], s0['sup_start']) == ('titled', False, 2, 0, 1) and BS.sup_hits(z, 0, s0['text'])[0] == [False, True]
    # the cap on a titled window of a holder: exactly WIN_CAP tokens are not cut; one more is; the supporting sentence behind the cap does not count
    def long_case(extra):
        r3 = copy.deepcopy(r)
        base = len(ag.ids(BS.titled(r3, h1, [(0, 'x'), (gp, r['sup'][h1][0])] if gp else [(0, 'x ' + r['sup'][h1][0])])))
        if gp:
            long = ' '.join(['y'] * (BS.WIN_CAP - base + 1 + extra))
            r3['shards'][h1][0][1].insert(0, long)
            txt = long + ' ' + r['sup'][h1][0]
        else:
            long = ' '.join(['y'] * (BS.WIN_CAP - base + 1 + extra))
            r3['shards'][h1][0][1].insert(0, long)
            txt = long + ' ' + r['sup'][h1][0]
        c3 = copy.deepcopy(ctrl2)
        c3[(r['id'], h1)]['texts'] = txt
        monkeypatch.setattr(PT, 'pointer_windows', fake_pointer(c3, calls))
        P3 = BS.BspPrompter(ag, 4, 400, 4, 1, 3, 's2t', 'a')
        w = P3.all_windows([r3], 't')[h1][0]
        return P3.slots[('t', r3['id'], h1)], w, len(ag.ids(BS.titled(r3, h1, BS.locate_sentences(r3, h1, txt, 2))))
    sl, w, full = long_case(0)
    assert full == BS.WIN_CAP and (sl['form'], sl['capped'], sl['n_tok'], sl['sup_hit']) == ('titled', False, BS.WIN_CAP, 1) and len(w) == BS.WIN_CAP
    sl, w, full = long_case(1)
    assert full == BS.WIN_CAP + 1 and (sl['form'], sl['capped'], sl['n_tok']) == ('titled', True, BS.WIN_CAP) and len(w) == BS.WIN_CAP
    n_sup = len(ag.ids(r['sup'][h1][0]))
    sl, w, full = long_case(n_sup)
    assert full == BS.WIN_CAP + n_sup and (sl['form'], sl['capped'], sl['n_tok'], sl['sup_hit'], sl['sup_start']) == ('titled', True, BS.WIN_CAP, 0, 0) and len(w) == BS.WIN_CAP


def test_parse_configs():
    assert BS.parse_configs('s2t/g, w64/a') == [('s2t', 'g'), ('w64', 'a')]
    for bad in ('', 's2t', 's2t/z', 'x/a', 's2t/a,s2t/a', 's2t/a/b'):
        with pytest.raises(SystemExit):
            BS.parse_configs(bad)


PTR_LAYER = '0'      # not the --sel-layer (1) of the tiny runs (two layers: 0 and 1): the two must not be swapped


def test_cli_tiny(monkeypatch):
    N = 4
    made, seen, gs_calls = [], [], []
    real_P, real_pw, real_gs = BS.BspPrompter, PT.pointer_windows, PT.gate_scores

    class Spy(real_P):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            made.append(self)
            self.sent = []

        def windows(self, batch, i, tag=''):
            out = super().windows(batch, i, tag)
            self.sent.append((tag, i, [ex['id'] for ex in batch], [list(w) for w in out]))
            return out

    def spy_pw(ag, exs, j, source, layer, k, max_ctx, **kw):
        wins, nones, info = real_pw(ag, exs, j, source, layer, k, max_ctx, **kw)
        for q, ex in enumerate(exs):
            seen.append((ex['id'], j, source, kw.get('sent_m', 0), [int(t) for t in wins[q]], bool(nones[q]), info['texts'][q], info['none_logp'][q], layer))
        return wins, nones, info

    def spy_gs(C, examples, layer, label):
        out = real_gs(C, examples, layer, label)
        gs_calls.append(([ex['id'] for ex in examples], layer, label, [list(x) for x in out]))
        return out

    monkeypatch.setattr(BS, 'BspPrompter', Spy)
    monkeypatch.setattr(PT, 'pointer_windows', spy_pw)
    monkeypatch.setattr(PT, 'gate_scores', spy_gs)
    with tempfile.TemporaryDirectory() as td:
        rows = T7.rows_for(13, N)
        tr, va, fr = rows[:6], rows[6:10], rows[10:13]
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
        # the calibrated gate needs --train
        with pytest.raises(SystemExit):
            BS.main(['--out', os.path.join(td, 'X'), '--configs', 's2t/g'] + ck + common)
        # a malformed row stops the run before the model is loaded
        bad = copy.deepcopy(va)
        hb = BS.holders(bad[-1])[0]
        bad[-1]['sup'][hb] = []
        D.write_jsonl(os.path.join(td, 'bad.jsonl'), bad)

        def boom(*_a, **_k):
            raise RuntimeError('the model was loaded')
        with monkeypatch.context() as mp:
            mp.setattr(L7, 'build_agent', boom)
            with pytest.raises(ValueError):
                BS.main(['--out', os.path.join(td, 'X2'), '--configs', 'w64/a'] + ck + [(os.path.join(td, 'bad.jsonl') if c == paths['val'] else c) for c in common])
            with pytest.raises(RuntimeError):
                BS.main(['--out', os.path.join(td, 'X3'), '--configs', 'w64/a'] + ck + common)
        out = os.path.join(td, 'BSP')
        cfgs = ['w64/a', 'w64/o', 's2t/a', 's2t/n', 's2t/g', 's2t/o']
        assert BS.main(['--out', out, '--configs', ','.join(cfgs), '--train', paths['train'], '--select-n', '5'] + ck + common) == 0
        s = json.load(open(os.path.join(out, 'summary.json')))
        assert s['job'] == 'bsp' and s['complete'] and s['configs'] == cfgs and s['splits'] == ['val', 'fresh'] and s['consts'] == dict(k_win=64, sent_m=2, win_cap=128)
        assert s['tsend']['role'] == 'tsend' and s['recv']['role'] == 'recv' and s['verify']['role'] == 'verify' and set(s['scripts_sha']) == set(BS.SCRIPTS)
        gf = s['gate_fit']
        assert gf['n_questions'] == 5 and gf['n_slots'] == 5 * N and gf['layer'] == int(PTR_LAYER) and 0.5 <= gf['accuracy'] <= 1.0
        tau = float(gf['tau'])
        # the gate is fitted on the FIRST 5 training questions, label 1 = uninformed, at the pointer layer
        assert len(gs_calls) == 1 and gs_calls[0][0] == [r['id'] for r in tr[:5]] and gs_calls[0][1] == int(PTR_LAYER) and gs_calls[0][2] == 'select'
        sc, un, _ar = gs_calls[0][3]
        assert un == [i not in r['gold_shards'] for r in tr[:5] for i in range(N)] or sorted(un) == sorted(i not in r['gold_shards'] for r in tr[:5] for i in range(N))
        tau2, acc2 = PT.fit_gate(sc, un)
        assert PT.jnum(tau2) == gf['tau'] and acc2 == gf['accuracy']
        tau_flip, _ = PT.fit_gate(sc, [not u for u in un])
        assert PT.jnum(tau_flip) != gf['tau']                                    # the test can tell a flipped label
        dt = s['data']['train']
        assert (dt['n'], dt['used'], dt['first_id'], dt['last_id']) == (6, 5, tr[0]['id'], tr[4]['id']) and len(dt['sha256']) == 64 and set(s['data']) == {'val', 'fresh', 'train'}
        assert {x[8] for x in seen} == {int(PTR_LAYER)}
        assert [(p.content, p.gate) for p in made] == [tuple(c.split('/')) for c in cfgs]
        assert all((p.N, p.max_ctx, p.k_ev, p.sel_layer, p.ptr_layer) == (N, 400, 4, 1, int(PTR_LAYER)) for p in made)
        by = {r['id']: r for r in va + fr}
        ptr = {(q, j, src, m): (w, nn, tx, lp) for q, j, src, m, w, nn, tx, lp, _l in seen}
        for P in made:
            assert {t for t, _i, _ids, _w in P.sent} == {f'val/{P.content}/{P.gate}', f'fresh/{P.content}/{P.gate}'}
            for _tag, i, ids, ws in P.sent:
                for qid, w in zip(ids, ws):
                    ex = by[qid]
                    win, nn, tx, lp = ptr[(qid, i, 'ptr', 0)] if P.content == 'w64' else ptr[(qid, i, 'ptrs', 2)]
                    silent = dict(a=False, n=nn, g=(lp > tau), o=(i not in ex['gold_shards']))[P.gate]
                    if P.content == 'w64':
                        full = win
                    else:
                        picks = BS.locate_sentences(ex, i, tx, 2)
                        assert tx is not None and picks is not None and len(picks) == 2          # every tiny shard has at least two sentences
                        full = [int(t) for t in P.ag.ids(BS.titled(ex, i, picks))]
                        assert P.ag.tok.decode(full).lower().replace(' ', '').count('title:') == len({p for p, _s in picks})   # the tiny tokenizer lower-cases
                    assert w == ([] if silent else full[:128])
        for sp, rs in (('val', va), ('fresh', fr)):
            assert list(s[sp]) == cfgs
            for c in cfgs:
                v = s[sp][c]
                content, gate = c.split('/')
                recs = json.load(open(os.path.join(out, f'preds_{sp}_{content}_{gate}.json')))
                assert [r['id'] for r in recs] == [r['id'] for r in rs] and v['n'] == len(rs) and v['windows']['n'] == N * len(rs) and v['windows']['informed_slots'] == 2 * len(rs)
                assert abs(v['em'] - 100.0 * sum(r['ok']['ver_sum'] for r in recs) / len(recs)) < 1e-9
                assert v['windows']['gate']['n'] == N * len(rs)                 # this evaluation only (the prompter is reset between splits)
                for r in recs:
                    assert len(r['sent']) == N and [x['informed'] for x in r['sent']] == [i in by[r['id']]['gold_shards'] for i in range(N)]
                    assert 'type' in r and r['type'] == by[r['id']].get('type')
                    assert all(x['text'] and (x['n_tok'] == 0) == x['silent'] for x in r['sent'])     # the content is recorded for silent agents too
                    if gate == 'o':
                        assert [x['silent'] for x in r['sent']] == [i not in by[r['id']]['gold_shards'] for i in range(N)]
                    if gate == 'a':
                        assert not any(x['silent'] for x in r['sent'])
                if gate == 'o':
                    assert v['windows']['empty_rate'] == 0.5 and v['windows']['silent_given_informed'] == 0.0 and v['windows']['silent_given_uninformed'] == 100.0
                if gate == 'a':
                    assert v['windows']['empty_rate'] == 0.0
                assert v['windows']['forms']['window' if content == 'w64' else 'titled'] == N * len(rs)
        # --splits val leaves fresh out; the anchor w64/a is B-PTR's ptr/64: the same windows, hence the same records as l8_bptr
        out2 = os.path.join(td, 'BSP2')
        assert BS.main(['--out', out2, '--configs', 'w64/a', '--splits', 'val'] + ck + common) == 0
        s2 = json.load(open(os.path.join(out2, 'summary.json')))
        assert s2['splits'] == ['val'] and 'fresh' not in s2 and s2['gate_fit'] is None and set(s2['data']) == {'val', 'fresh'} and not os.path.exists(os.path.join(out2, 'preds_fresh_w64_a.json'))
        out3 = os.path.join(td, 'BPTR')
        assert BP.main(['--out', out3, '--configs', 'ptr/64'] + ck + common) == 0
        a = json.load(open(os.path.join(out2, 'preds_val_w64_a.json')))
        b = json.load(open(os.path.join(out3, 'preds_val_ptr_k64.json')))
        assert len(a) == len(b) == len(va)
        for x, y in zip(a, b):
            x = dict(x)
            x.pop('sent')
            x.pop('type')
            assert x == y
        s3 = json.load(open(os.path.join(out3, 'summary.json')))
        assert s2['val']['w64/a']['em_variants'] == s3['val']['ptr/k64']['em_variants'] and s2['val']['w64/a']['doc_ctx'] == s3['val']['ptr/k64']['doc_ctx']
        # never overwrite
        with pytest.raises(SystemExit):
            BS.main(['--out', out2, '--configs', 'w64/a', '--splits', 'val'] + ck + common)
