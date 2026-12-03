"""test_l8_onset.py (Claude, 2026-12-03): CPU tests of ladder L8 (D8-98): the projection, the read positions of every arm, and the two CLI
jobs end to end on tiny models with N = 3 agents.  python -B -m pytest scripts/claude_v342/test_l8_onset.py -q -p no:cacheprovider"""
import json
import os
import sys
import tempfile

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import l1_data as D  # noqa: E402
import l1_model as M  # noqa: E402
import l7_nagents as L7  # noqa: E402
import l8_onset as L8  # noqa: E402
import test_l7_nagents as T7  # noqa: E402

RUNNER = os.path.join(HERE, 'l8_onset.py')
L7RUNNER = os.path.join(HERE, 'l7_nagents.py')


def test_slot_proj():
    torch.manual_seed(0)
    d, L, S, B = 16, 3, 2, 4
    p = L8.SlotProj(d, L, S, emb_norm=2.0)
    H = torch.randn(B, S, L, d) * 50.0                       # a large norm, like the attention sink
    out = p(H)
    assert out.shape == (B, S * L, d)
    # identity init: every soft token = LayerNorm(h) * scale, so its norm is emb_norm whatever the input norm
    assert torch.allclose(out.norm(dim=-1), torch.full((B, S * L), 2.0), atol=1e-3)
    # slot order: sender-major, then layer
    ln0 = torch.nn.functional.layer_norm(H[:, 1, 2], (d,)) * (2.0 / d ** 0.5)
    assert torch.allclose(out[:, 1 * L + 2], ln0, atol=1e-4)
    assert sum(q.numel() for q in p.parameters()) == L * (2 * d + d * d + d) + L + L * d + S * d
    try:
        p(torch.randn(B, S + 1, L, d))
        raise AssertionError('shape check missing')
    except ValueError:
        pass


def _tiny_agent(rows):
    tiny = M.tiny_models(rows + [L8.TINY_WORDS], 5)
    m, t = tiny[M.TINY_NAMES[0]]
    return L7.AgentN.from_pretrained_objects(m, t, M.TINY_NAMES[0], lora=True, grad_ckpt=False)


def test_read_positions():
    N = 3
    rows = T7.rows_for(4, N)
    ag = _tiny_agent(rows)
    P = L7.Prompter(ag, N, 400, 4, 1)
    layers = [1, 2]
    for arm in ('onset', 'first', 'end'):
        H, info = L8.sender_states(ag, P, rows, 0, arm, layers, 3)
        assert H.shape == (4, 2, ag.d_model) and H.dtype == torch.float32
        for b in range(4):
            pl, al, pos = info['prompt_len'][b], info['ans_len'][b], info['pos'][b]
            if arm == 'onset':
                assert pos == pl - 1 and al == 0
            elif al == 0:
                assert pos == pl - 1
            elif arm == 'first':
                assert pos == pl
            else:
                assert pos == pl + al - 1
    # the onset state does not depend on anything after the prompt: reading it from the prompt + answer pass gives the same vector
    H0, _ = L8.sender_states(ag, P, rows, 1, 'onset', layers, 3)
    pcs = P.pieces(rows, 1, 'own')
    ag.use('default')
    prompts = [list(p) + list(s) for p, s, _ in pcs]
    A = ag.assemble([(p, [ag.ids(' alpha')[0]], []) for p in prompts], None, 'right', embeds=False)
    out = ag.decoder(input_ids=A['ids'], attention_mask=A['mask'], output_hidden_states=True, use_cache=False)
    for b in range(4):
        h = torch.stack([out.hidden_states[l][b, len(prompts[b]) - 1] for l in layers]).float()
        assert torch.allclose(h, H0[b], atol=1e-4)
    # receiver pieces: the soft tokens sit right after the hint, the question follows
    hint, post = ag.ids(L8.HINT), ag.ids(L8.SLOT_POST)
    rp = L8.recv_pieces(ag, P, rows, 0, hint, post, target='answer')
    for (pre, suf, ans), ex in zip(rp, rows):
        assert pre[-len(hint):] == hint and suf[:len(post)] == post and ans[-1] == ag.eos
    Hs = [torch.full((4, 2, ag.d_model), float(j)) for j in range(N)]
    st = L8.stack_others(Hs, 1)
    assert st.shape == (4, N - 1, 2, ag.d_model) and float(st[0, 0, 0, 0]) == 0.0 and float(st[0, 1, 0, 0]) == 2.0


def test_cli_tiny():
    N = 3
    with tempfile.TemporaryDirectory() as td:
        rows = T7.rows_for(8, N)
        tr, va, fr = rows[:4], rows[4:6], rows[6:8]
        for r in va:
            r['id'] += 'v'
        for r in fr:
            r['id'] += 'f'
        paths = {}
        for name, rs in (('train', tr), ('val', va), ('fresh', fr)):
            paths[name] = os.path.join(td, f'{name}.jsonl')
            D.write_jsonl(paths[name], rs)
        common = ['--n-agents', str(N), '--seed', '5', '--train', paths['train'], '--val', paths['val'], '--fresh', paths['fresh'], '--tiny', '--keep-preds', '--allow-fallback-data',
                  '--gen-batch', '2', '--warmup', '1', '--log-every', '1', '--max-ctx-tokens', '400', '--k-ev', '4', '--max-new-tokens', '3', '--sel-layer', '1', '--layers', '1,2']
        runs = os.path.join(td, 'runs')
        for arm in ('onset', 'end', 'first'):
            out = os.path.join(runs, f'RECV8-{arm}-N{N}-s5')
            T7.run([RUNNER, '--job', 'recv', '--arm', arm, '--out', out, '--steps', '2', '--batch', '2'] + common, td)
            s = json.load(open(os.path.join(out, 'summary.json')))
            assert s['job'] == 'recv' and s['arm'] == arm and s['prereg'] == 'D8-98' and s['complete'] and s['train_complete']
            assert s['train']['steps_done'] == 2 and s['train']['param_counts']['adapter'] > 0 and s['train']['param_counts']['lora'] > 0
            for sp in ('val', 'fresh'):
                v = s[sp]
                assert v['n'] == 2 and len(v['em_agent']) == N and set(v['em_by_bucket']) == {'own', 'other', 'none'}
                assert sum(b['n'] for b in v['em_by_bucket'].values()) == 2 * N
            assert set(s['controls']) == {'shuf', 'zero'} and s['controls']['shuf']['control'] == 'shuf'
            assert s['channel']['vectors_per_sender'] == 2 and s['channel']['sender_decode_steps'] == (0 if arm == 'onset' else 3)
            ck = torch.load(os.path.join(out, 'trainable.pt'), map_location='cpu', weights_only=False)
            assert ck['role'] == 'lrecv' and ck['arm'] == arm and ck['layers'] == [1, 2] and all('.lrecv.' in k for k in ck['state'])
            assert 'scale' in ck['proj'] and ck['proj']['lin.0.weight'].dtype == torch.float16
            pv = json.load(open(os.path.join(out, 'preds_val.json')))
            assert len(pv) == 2 and len(pv[0]['tops']) == N
        # the cached own answers: the arm `end` trained from the cache gives the same loss history as with generation on the fly
        own = os.path.join(runs, f'OWN-N{N}-s5')
        T7.run([RUNNER, '--job', 'own', '--out', own] + common, td)
        oj = json.load(open(os.path.join(own, 'own_answers.json')))
        assert oj['n'] == 4 and all(len(v) == N for v in oj['answers'].values())
        out2 = os.path.join(runs, f'RECV8-end-cached-N{N}-s5')
        T7.run([RUNNER, '--job', 'recv', '--arm', 'end', '--answers-from', own, '--out', out2, '--steps', '2', '--batch', '2'] + common, td)
        s2 = json.load(open(os.path.join(out2, 'summary.json')))
        s1 = json.load(open(os.path.join(runs, f'RECV8-end-N{N}-s5', 'summary.json')))
        assert s2['sender_answers_cached_rate'] == 1.0 and s1['sender_answers_cached_rate'] == 0.0
        assert abs(s2['train']['loss_first100'] - s1['train']['loss_first100']) < 1e-4 and s2['val']['em_agent'] == s1['val']['em_agent']
        # onset_s needs the text sender of l7_nagents
        ts = os.path.join(runs, f'TSEND-N{N}-s5')
        T7.run([L7RUNNER, '--job', 'tsend', '--out', ts, '--steps', '2', '--batch', '2', '--stage2-examples', '2', '--n-agents', str(N), '--seed', '5', '--train', paths['train'], '--val', paths['val'],
                '--fresh', paths['fresh'], '--tiny', '--allow-fallback-data', '--eval-batch', '2', '--gen-batch', '2', '--score-batch', '4', '--warmup', '1', '--log-every', '1', '--max-ctx-tokens', '400',
                '--k-ev', '4', '--budget', '8', '--max-new-tokens', '3', '--sel-layer', '1'], td)
        out = os.path.join(runs, f'RECV8-onset_s-N{N}-s5')
        T7.run([RUNNER, '--job', 'recv', '--arm', 'onset_s', '--tsend-from', ts, '--out', out, '--steps', '2', '--batch', '2'] + common, td)
        s = json.load(open(os.path.join(out, 'summary.json')))
        assert s['arm'] == 'onset_s' and s['tsend'] is not None and s['channel']['sender_decode_steps'] == 0
        # the probe job
        out = os.path.join(runs, f'PROBE-N{N}-s5')
        T7.run([RUNNER, '--job', 'probe', '--out', out, '--probe-stride', '1'] + common, td)
        s = json.load(open(os.path.join(out, 'summary.json')))
        pr = s['probe']
        assert pr['n_rows'] == 2 * N and pr['layers'] == [0, 1, 2] and set(pr['positions']) == {'onset', 'first', 'end'}
        assert len(pr['positions']['onset']['logit_lens_own_first']) == 3 and len(pr['positions']['end']['mean_vec_energy']) == 3
        assert all(0.0 <= x <= 100.0 for x in pr['positions']['onset']['logit_lens_own_first'])
        # never overwrite
        import subprocess
        r = subprocess.run([sys.executable, '-B', RUNNER, '--job', 'probe', '--out', out] + common, capture_output=True, text=True, cwd=td, env=dict(os.environ, CUDA_VISIBLE_DEVICES=''))
        assert r.returncode != 0 and 'never overwrite' in (r.stdout + r.stderr)


def test_ptr_tiny():
    import l8_ptr as PT
    N = 3
    rows = T7.rows_for(8, N)
    ag = _tiny_agent(rows)
    ag.add_role('tsend')
    for source in PT.SOURCES:
        wins, nones, info = PT.pointer_windows(ag, rows[:4], 0, source, 1, 4, 400)
        assert len(wins) == 4 and all(len(w) <= 4 for w in wins) and len(nones) == 4 and all(0.0 <= m <= 1.0 + 1e-6 for m in info['window_mass'])
        # the window is a contiguous slice of the sender's own document tokens
        nb = 1 if ag.bos is not None else 0
        for b, ex in enumerate(rows[:4]):
            ids, n_doc, _ = PT.fit_with_doc(ag, ex, 0, (lambda e: L7.doc_parts(e, 0)) if source == 'b0win' else (lambda e: L7.sender_parts(e, 0)), 400)
            doc = ids[nb:nb + n_doc]
            w = wins[b]
            assert any(doc[k:k + len(w)] == w for k in range(len(doc) - len(w) + 1))
    with tempfile.TemporaryDirectory() as td:
        tr, va, fr = rows[:4], rows[4:6], rows[6:8]
        for r in va:
            r['id'] += 'v'
        for r in fr:
            r['id'] += 'f'
        paths = {}
        for name, rs in (('train', tr), ('val', va), ('fresh', fr)):
            paths[name] = os.path.join(td, f'{name}.jsonl')
            D.write_jsonl(paths[name], rs)
        c7 = ['--n-agents', str(N), '--seed', '5', '--train', paths['train'], '--val', paths['val'], '--fresh', paths['fresh'], '--tiny', '--allow-fallback-data', '--eval-batch', '2', '--gen-batch', '2',
              '--score-batch', '4', '--warmup', '1', '--log-every', '1', '--max-ctx-tokens', '400', '--k-ev', '4', '--budget', '8', '--max-new-tokens', '3', '--sel-layer', '1']
        runs = os.path.join(td, 'runs')
        ts, trv = os.path.join(runs, f'TSEND-N{N}-s5'), os.path.join(runs, f'TRECV-N{N}-s5')
        T7.run([L7RUNNER, '--job', 'tsend', '--out', ts, '--steps', '2', '--batch', '2', '--stage2-examples', '2'] + c7, td)
        T7.run([L7RUNNER, '--job', 'trecv', '--out', trv, '--tsend-from', ts, '--steps', '2', '--stage2-steps', '1', '--batch', '2'] + c7, td)
        out = os.path.join(runs, f'PTR-N{N}-s5')
        T7.run([os.path.join(HERE, 'l8_ptr.py'), '--out', out, '--tsend-from', ts, '--trecv-from', trv, '--n-agents', str(N), '--seed', '5', '--train', paths['train'], '--val', paths['val'],
                '--fresh', paths['fresh'], '--tiny', '--allow-fallback-data', '--keep-preds', '--eval-batch', '2', '--gen-batch', '2', '--max-ctx-tokens', '400', '--k-ev', '4', '--budget', '8',
                '--max-new-tokens', '3', '--sel-layer', '1', '--ptr-layers', '0,1', '--configs', 'ptr/8,ptr/4,ptrq/8,b0win/8', '--select-n', '3'], td)
        s = json.load(open(os.path.join(out, 'summary.json')))
        assert s['job'] == 'ptr' and s['prereg'] == 'D8-98' and s['complete']
        for sp in ('val', 'fresh'):
            assert set(s[sp]) == {'gen', 'ptr/k8', 'ptr/k4', 'ptrq/k8', 'b0win/k8'}
            for k, v in s[sp].items():
                assert v['n'] == 2 and len(v['em_agent']) == N and 'total_s_per_example' in v['timing']
        assert s['selection']['ptr/chosen'] in (0, 1) and s['selection']['ptrq/chosen'] in (0, 1) and s['selection']['b0win/chosen'] == 1 and 'ptr/k8/L0' in s['selection']
        pv = json.load(open(os.path.join(out, 'preds_val.json')))
        assert len(pv) == 2 and set(pv[0]['tops']) == set(s['val'])


def test_ptr2_sentences_and_gate():
    """PTR2 (D8-98 appendix 7): sentence spans, the sentence pointer and the ungated pointer"""
    import l8_ptr as PT
    N = 3
    rows = T7.rows_for(8, N)
    ag = _tiny_agent(rows)
    ag.add_role('tsend')
    nb = 1 if ag.bos is not None else 0
    build = lambda e: L7.sender_parts(e, 0)                                 # noqa: E731
    for ex in rows[:4]:
        ids, n_doc, tr = PT.fit_with_doc(ag, ex, 0, build, 400)
        assert tr == 0
        sp = PT.sentence_spans(ag, ex, 0, n_doc)
        sents = [str(s).strip() for _t, ss in ex['shards'][0] for s in ss if str(s).strip()]
        assert [s.strip() for _lo, _hi, s in sp] == sents                   # every sentence found, in document order
        doc = ids[nb:nb + n_doc]
        prev = 0
        for lo, hi, s in sp:
            assert prev <= lo < hi <= n_doc                                 # increasing, disjoint, inside the document region
            assert L7.norm(PT.window_text(ag, doc[lo:hi])) == L7.norm(s)    # the tokens of the span are exactly the sentence (titles excluded)
            prev = hi
    # the ungated pointer reads the same window and the same onset decision as ptr
    w0, n0, _ = PT.pointer_windows(ag, rows[:4], 0, 'ptr', 1, 4, 400)
    w1, n1, _ = PT.pointer_windows(ag, rows[:4], 0, 'ptra', 1, 4, 400)
    assert w0 == w1 and n0 == n1
    # the sentence pointer: one sentence = the sentence with the largest attention mass; all sentences = the whole shard text in order
    cache = {}
    for src in PT.SENT:
        w, _n, info = PT.pointer_windows(ag, rows[:4], 0, src, 1, 8, 400, sent_m=1, span_cache=cache)
        for b, ex in enumerate(rows[:4]):
            sents = [str(s).strip() for _t, ss in ex['shards'][0] for s in ss if str(s).strip()]
            assert info['texts'][b].strip() in sents and not info['fallback'][b] and 0.0 <= info['window_mass'][b] <= 1.0 + 1e-6
            ids, n_doc, _ = PT.fit_with_doc(ag, ex, 0, build, 400)
            lo, hi = next((lo, hi) for lo, hi, s in cache[(ex['id'], 0, 400)][0] if s == info['texts'][b])
            assert w[b] == ids[nb + lo:nb + hi]
        assert all(info['span_exact']) and info['picked'] == 4 and info['picked_cut'] == 0 and not any(info['shortened'])
        assert info['span_s_attr'] > 0.0 and (info['span_s'] == info['span_s_attr'] if src == PT.SENT[0] else info['span_s'] == 0.0)   # the cache
        w, _n, info = PT.pointer_windows(ag, rows[:4], 0, src, 1, 8, 400, sent_m=99, span_cache=cache)
        for b, ex in enumerate(rows[:4]):
            assert info['texts'][b] == ' '.join(str(s) for _t, ss in ex['shards'][0] for s in ss if str(s).strip())     # the raw sentences, as in the gold message
    # the picked sentence has the largest mass: brute force from the attention row of the onset position
    ex = rows[0]
    ids, n_doc, _ = PT.fit_with_doc(ag, ex, 0, build, 400)
    ag.use('tsend')
    A = ag.assemble([(ids, [], [])], None, 'right', embeds=False)
    att = ag.decoder(input_ids=A['ids'], attention_mask=A['mask'], output_attentions=True, use_cache=False).attentions[1]
    s0 = int(A['start'][0])
    row = att[0, :, s0 + len(ids) - 1, s0 + nb:s0 + nb + n_doc].float().mean(0).clone()
    row[:L7.SINK_SKIP] = 0.0
    sp = PT.sentence_spans(ag, ex, 0, n_doc)
    best = max(range(len(sp)), key=lambda r: (float(row[sp[r][0]:sp[r][1]].sum()), -r))
    _w, _n, info = PT.pointer_windows(ag, [ex], 0, 'ptrs', 1, 8, 400, sent_m=1)
    assert info['texts'][0] == sp[best][2]
    # a shortened prompt: the sentences that survive in full are spans, the sentence that the shortening cut is one more span
    for mc, n_full in ((60, 3), (40, 0)):
        ids, n_doc, tr, ex_fit = PT.fit_with_doc_ex(ag, ex, 0, build, mc)
        assert tr != 0 and PT.fit_with_doc(ag, ex, 0, build, mc) == (ids, n_doc, tr)
        sp = PT.sentence_spans(ag, ex_fit, 0, n_doc, orig=ex)
        full = [str(s).strip() for _t, ss in ex['shards'][0] for s in ss if str(s).strip()]
        assert sp and sum(s.strip() in full for _lo, _hi, s in sp) == n_full
        doc, prev = ids[nb:nb + n_doc], 0
        for lo, hi, s in sp:
            assert prev <= lo < hi <= n_doc and L7.norm(PT.window_text(ag, doc[lo:hi])) == L7.norm(s)
            assert any(o.startswith(s.strip()) for o in full)               # a whole sentence or the beginning of one
            prev = hi
        w, _n, info = PT.pointer_windows(ag, [ex], 0, 'ptrs', 1, 6, mc, sent_m=1)
        assert not info['fallback'][0] and info['texts'][0] in [s for _lo, _hi, s in sp] and info['shortened'] == [True] and info['picked'] == 1
        assert info['picked_cut'] == int(info['texts'][0].strip() not in full)
        w, _n, info = PT.pointer_windows(ag, [ex], 0, 'ptrs', 1, 6, mc, sent_m=99)
        assert info['picked'] == len(sp) and info['picked_cut'] == len(sp) - n_full
    # sentences that cannot be located: the contiguous window of k tokens
    keep = PT.sentence_spans
    PT.sentence_spans = lambda *a, **k: None
    try:
        w, _n, info = PT.pointer_windows(ag, rows[:2], 0, 'ptrs', 1, 6, 400, sent_m=1)
    finally:
        PT.sentence_spans = keep
    w0, _n, _i = PT.pointer_windows(ag, rows[:2], 0, 'ptr', 1, 6, 400)
    assert all(info['fallback']) and all(t is None for t in info['texts']) and w == w0
    # ... and through the messages: the fallback window has 32 tokens per requested sentence and is counted
    import types
    C = dict(args=types.SimpleNamespace(gen_batch=2, budget=64), ag=ag, N=N, P=types.SimpleNamespace(max_ctx=400), deadline=None)
    PT.sentence_spans = lambda *a, **k: None
    try:
        m_f, st_f = PT.messages_from_pointer(C, rows[:2], 'ptrsa', 1, 2, False, 't')
    finally:
        PT.sentence_spans = keep
    m_w, st_w = PT.messages_from_pointer(C, rows[:2], 'ptra', 1, 2 * PT.SENT_FALLBACK_K, False, 't')
    assert m_f == m_w and st_f['fallback_windows'] == 2 * N and st_f['fallback_rate'] == 1.0 and st_f['picked_sentences'] == 0 and st_w['shortened_prompts'] == 0
    C.pop('span_cache', None)
    m_s, st_s = PT.messages_from_pointer(C, rows[:2], 'ptrsa', 1, 2, False, 't')
    assert st_s['fallback_windows'] == 0 and st_s['picked_sentences'] == 2 * 2 * N and st_s['picked_cut_sentences'] == 0 and st_s['span_s_per_example'] > 0.0
    m_s2, st_s2 = PT.messages_from_pointer(C, rows[:2], 'ptrsa', 1, 2, False, 't')          # the spans now come from the cache: the same charge
    assert m_s2 == m_s and abs(st_s2['span_s_per_example'] - st_s['span_s_per_example']) < 1e-12
    for key in list(C['span_cache']):                                       # a recorded cost of 7 s per sender: it is part of the sender time
        C['span_cache'][key] = (C['span_cache'][key][0], 7.0)
    _m3, st_s3 = PT.messages_from_pointer(C, rows[:2], 'ptrsa', 1, 2, False, 't')
    assert abs(st_s3['span_s_per_example'] - 7.0 * N) < 1e-9 and st_s3['sender_s_per_example'] >= 7.0 * N
    C2 = dict(C, P=types.SimpleNamespace(max_ctx=60))
    C2.pop('span_cache', None)
    _m, st_c = PT.messages_from_pointer(C2, rows[:2], 'ptrsa', 1, 99, False, 't')
    assert st_c['shortened_prompts'] == 2 * N and st_c['shortened_rate'] == 1.0 and st_c['picked_cut_sentences'] > 0 and st_c['fallback_windows'] == 0


def test_ptr2_odd_text():
    """review_ptr2 findings 1, 6, 7, 10: sentences with leading spaces, empty sentences, titles that occur in the scaffold, non-NFC text"""
    import copy
    import unicodedata
    import l8_ptr as PT
    N = 3
    rows = T7.rows_for(4, N)
    odd = []
    for ex in rows:
        ex = copy.deepcopy(ex)
        for p, par in enumerate(ex['shards'][0]):
            sents = [str(x) for x in par[1]]
            par[1] = [sents[0]] + [' ' + x for x in sents[1:]]              # the HotpotQA style: later sentences carry a leading space
            if p == 0:
                par[1] = [''] + par[1]                                       # an empty first sentence
                par[0] = 'Title'                                             # a title that also occurs in the scaffold
        odd.append(ex)
    ag = _tiny_agent(rows + odd)
    ag.add_role('tsend')
    nb = 1 if ag.bos is not None else 0
    build = lambda e: L7.sender_parts(e, 0)                                 # noqa: E731
    for ex in odd:
        raw = [str(x) for _t, ss in ex['shards'][0] for x in ss if str(x).strip()]
        for mc in (400, 60, 40):
            ids, n_doc, tr, ex_fit = PT.fit_with_doc_ex(ag, ex, 0, build, mc)
            sp = PT.sentence_spans(ag, ex_fit, 0, n_doc, orig=(ex if tr else None))
            assert sp is not None and (tr != 0) == (mc < 400)
            doc, prev = ids[nb:nb + n_doc], 0
            for k, (lo, hi, s) in enumerate(sp):
                assert prev <= lo < hi <= n_doc and L7.norm(PT.window_text(ag, doc[lo:hi])) == L7.norm(s)
                assert 'title' not in PT.window_text(ag, doc[lo:hi]).lower().split()
                assert any(o.strip().startswith(s.strip()) for o in raw)    # a whole sentence or the beginning of one, never several
                prev = hi
            if not tr:
                assert [s for _lo, _hi, s in sp] == raw                     # the raw text, leading spaces kept
        # the message joins the raw sentences with one space: the format of the gold message (' ' + ' '.join(sup))
        _w, _n, info = PT.pointer_windows(ag, [ex], 0, 'ptrsa', 1, 8, 400, sent_m=99)
        assert info['texts'][0] == ' '.join(raw) and '  ' in info['texts'][0]
    # a chunk that is not the beginning of its paragraph is refused (counted as a fallback), not swallowed as one long span
    ex = copy.deepcopy(rows[0])
    ids, n_doc, tr, ex_fit = PT.fit_with_doc_ex(ag, ex, 0, build, 60)
    assert tr != 0 and PT.sentence_spans(ag, ex_fit, 0, n_doc, orig=ex) is not None
    bad = copy.deepcopy(ex)
    first = str(bad['shards'][0][0][1][0])
    bad['shards'][0][0][1][0] = first[:-1] + ('x' if first[-1] != 'x' else 'y')        # the original first sentence differs from the text in the prompt
    assert PT.sentence_spans(ag, ex_fit, 0, n_doc, orig=bad) is None
    assert PT.sentence_spans(ag, ex, 0, PT.fit_with_doc(ag, ex, 0, build, 400)[1], orig=None) is not None
    assert PT.sentence_spans(ag, bad, 0, PT.fit_with_doc(ag, bad, 0, build, 400)[1], orig=None) is not None
    gone = copy.deepcopy(ex)
    gone['shards'][0][0][0] = 'no such title'
    assert PT.sentence_spans(ag, ex, 0, 50, orig=None) is not None and PT.sentence_spans(ag, ex_fit, 0, n_doc, orig=gone) is None
    # a decomposed character in the original, its composed form in the chunk (a tokenizer that normalises to NFC decodes to NFC text)
    nfd = unicodedata.normalize('NFD', 'caf\u00e9')
    assert nfd != 'caf\u00e9'
    e2 = copy.deepcopy(rows[1])
    for par in e2['shards'][0]:
        par[1] = [nfd + ' ' + str(par[1][0])] + [str(x) for x in par[1][1:]]
    fit = copy.deepcopy(e2)
    for par in fit['shards'][0]:
        ss = [unicodedata.normalize('NFC', x) for x in par[1]]
        par[1] = [ss[0] + ' ' + ss[1][:len(ss[1]) // 2].strip()]           # the first sentence in full, the second one cut
    n_doc = len(ag.ids(L7.doc_parts(fit, 0)[0])) - 1
    sp = PT.sentence_spans(ag, fit, 0, n_doc, orig=e2)
    assert sp is not None and len(sp) == 2 * len(e2['shards'][0])
    for p_, par in enumerate(e2['shards'][0]):
        assert sp[2 * p_][2] == par[1][0] and par[1][1].startswith(sp[2 * p_ + 1][2]) and sp[2 * p_ + 1][2] != par[1][1]
    assert PT.sentence_spans(ag, fit, 0, n_doc, orig=copy.deepcopy(rows[1])) is None        # without the first word the chunk does not start the paragraph


def test_ptr2_forced_gate():
    """review_ptr2 finding 3: the tiny model never starts a message with ' (none)', so the gate is forced through the output head"""
    import types
    import l8_ptr as PT
    N = 3
    rows = T7.rows_for(8, N)
    ag = _tiny_agent(rows)
    ag.add_role('tsend')
    none_id = ag.ids(PT.NONE_TEXT)[0]

    class Boost(torch.nn.Module):
        """every second call makes the none token the most likely one"""
        def __init__(self, base):
            super().__init__()
            self.base, self.calls = base, 0

        def forward(self, h):
            lg = self.base(h)
            self.calls += 1
            if self.calls % 2 == 0:
                lg = lg.clone()
                lg[..., none_id] = lg.max() + 50.0
            return lg

    keep = ag.lm_head
    boost = Boost(keep)
    C = dict(args=types.SimpleNamespace(gen_batch=2, budget=8), ag=ag, N=N, P=types.SimpleNamespace(max_ctx=400), deadline=None)
    out = {}
    try:
        ag.lm_head = boost
        for src, k, use_none in (('ptr', 4, True), ('ptra', 4, False), ('ptra', 4, True), ('ptrs', 1, True), ('ptrsa', 1, False), ('ptrsa', 1, True), ('b0win', 4, False)):
            boost.calls = 0
            out[(src, use_none)] = PT.messages_from_pointer(C, rows[:4], src, 1, k, use_none, 't')
        C['gate_tau'] = -1.0
        for src, k in (('ptrg', 4), ('ptrsg', 1)):
            boost.calls = 0
            out[(src, True)] = PT.messages_from_pointer(C, rows[:4], src, 1, k, True, 't')
        boost.calls = 0
        sc, un, ar = PT.gate_scores(C, rows[:4], 1, 't')
    finally:
        ag.lm_head = keep
    fired, k = {}, 0
    for idx in M.chunks(list(range(4)), 2):                                 # the order of the calls: batch, sender, example
        for j in range(N):
            for q in idx:
                k += 1
                fired[(j, q)] = (k % 2 == 0)
    assert ar == [k_ % 2 == 0 for k_ in range(1, 4 * N + 1)] and all((s_ > -1.0) == a_ for s_, a_ in zip(sc, ar))
    for gated, free in ((('ptr', True), ('ptra', False)), (('ptrs', True), ('ptrsa', False)), (('ptrg', True), ('ptra', False)), (('ptrsg', True), ('ptrsa', False))):
        (mg, sg), (mf, sf) = out[gated], out[free]
        for j in range(N):
            for q in range(4):
                assert mf[j][q] != '(none)'                                 # the ungated source always sends its window
                assert mg[j][q] == ('(none)' if fired[(j, q)] else mf[j][q])
        assert sg['none_rate'] == 0.5 and sf['none_rate'] == 0.0
        assert sg['gate']['argmax_given_informed'] == sf['gate']['argmax_given_informed'] and sg['gate']['auroc'] == sf['gate']['auroc']
    for src in ('ptra', 'ptrsa'):                                           # the ungated sources ignore use_none
        assert out[(src, True)][0] == out[(src, False)][0] and out[(src, True)][1]['none_rate'] == 0.0
    assert all(m != '(none)' for row in out[('b0win', False)][0] for m in row) and 'gate' not in out[('b0win', False)][1]
    g = out[('ptr', True)][1]['gate']
    n_inf = sum(1 for u in un if not u)
    assert g['n'] == 4 * N and abs(g['uninformed_share'] - (1.0 - n_inf / (4 * N))) < 1e-12


def test_ptr2_calibrated_gate():
    """D8-98 appendix 8: the gate statistics and the calibrated gate (ptrg / ptrsg)"""
    import types
    import numpy as np
    import l8_ptr as PT
    inf = float('inf')
    # AUROC with ties, and the threshold fit (the largest among the equally accurate thresholds)
    assert PT.auroc([0.1, 0.4, 0.35, 0.8], [0, 0, 1, 1]) == 0.75 and PT.auroc([1, 1, 1], [0, 1, 1]) == 0.5 and PT.auroc([1, 2], [1, 1]) is None
    assert PT.auroc([3, 2, 1], [1, 1, 0]) == 1.0 and PT.auroc([1, 2, 3], [1, 1, 0]) == 0.0
    assert PT.fit_gate([-5.0, -4.0, -1.0, -0.5], [0, 0, 1, 1]) == (-2.5, 1.0)
    assert PT.fit_gate([-5.0, -4.0], [0, 0]) == (inf, 1.0) and PT.fit_gate([-5.0, -4.0], [1, 1]) == (-inf, 1.0)
    tau, acc = PT.fit_gate([-3.0, -2.0, -1.0], [0, 1, 0])
    assert tau == inf and abs(acc - 2.0 / 3.0) < 1e-12                      # -2.5 is as accurate: the larger threshold wins
    assert PT.jnum(inf) == 'inf' and PT.jnum(-inf) == '-inf' and PT.jnum(-2.5) == -2.5 and PT.jnum(None) is None
    g = PT.gate_stats([-0.1, -3.0, -0.2, -4.0], [True, False, False, False], [True, False, True, False], [True, False, False, False], -0.15)
    assert g['n'] == 4 and g['uninformed_share'] == 0.25 and g['fired_given_uninformed'] == 1.0 and g['fired_given_informed'] == 0.0 and g['argmax_accuracy'] == 0.75
    assert abs(g['argmax_given_informed'] - 1.0 / 3.0) < 1e-12 and g['auroc'] == 1.0 and g['tau'] == -0.15
    N = 3
    rows = T7.rows_for(8, N)
    ag = _tiny_agent(rows)
    ag.add_role('tsend')
    # the score is a log probability; ptrg reads the same window and the same onset decision as ptr; b0win has no sender prompt
    w0, n0, i0 = PT.pointer_windows(ag, rows[:4], 0, 'ptr', 1, 4, 400)
    assert all(lp is not None and lp <= 0.0 for lp in i0['none_logp'])
    # second review round, R1 (a): the score is the log-probability of the first token of " (none)" under the causal LM on the
    # single unpadded prompt (not the largest log-probability)
    ag.use('tsend')
    none_id = ag.ids(PT.NONE_TEXT)[0]
    n_below = 0
    for b in range(4):
        ids = PT.fit_with_doc_ex(ag, rows[b], 0, lambda e: L7.sender_parts(e, 0), 400)[0]
        with torch.no_grad():
            lp = torch.log_softmax(ag.model(input_ids=torch.tensor([ids], device=ag.device)).logits[0, -1].float(), -1)
        assert abs(float(lp[none_id]) - i0['none_logp'][b]) < 1e-4 and n0[b] == bool(int(lp.argmax()) == none_id)
        n_below += int(float(lp[none_id]) < float(lp.max()) - 1e-3)
    assert n_below > 0
    w1, n1, i1 = PT.pointer_windows(ag, rows[:4], 0, 'ptrg', 1, 4, 400)
    assert (w1, n1, i1['none_logp']) == (w0, n0, i0['none_logp'])
    assert PT.pointer_windows(ag, rows[:4], 0, 'b0win', 1, 4, 400)[2]['none_logp'] == [None] * 4
    C = dict(args=types.SimpleNamespace(gen_batch=2, budget=8), ag=ag, N=N, P=types.SimpleNamespace(max_ctx=400), deadline=None)
    m_ptr, st_ptr = PT.messages_from_pointer(C, rows[:4], 'ptr', 1, 4, True, 't')
    m_a, st_a = PT.messages_from_pointer(C, rows[:4], 'ptra', 1, 4, False, 't')
    assert st_ptr['gate']['fired_given_informed'] == st_ptr['gate']['argmax_given_informed'] and st_ptr['gate']['tau'] is None and st_ptr['gate']['n'] == 4 * N
    assert st_a['none_rate'] == 0.0 and st_a['gate']['fired_given_informed'] in (0.0, None) and st_a['gate']['fired_given_uninformed'] in (0.0, None)
    assert st_a['gate']['argmax_given_informed'] == st_ptr['gate']['argmax_given_informed'] and st_a['gate']['auroc'] == st_ptr['gate']['auroc']
    _m, st_b = PT.messages_from_pointer(C, rows[:4], 'b0win', 1, 4, False, 't')
    assert 'gate' not in st_b
    try:
        PT.messages_from_pointer(C, rows[:4], 'ptrg', 1, 4, True, 't')
        raise AssertionError('ptrg without a fitted threshold must fail')
    except ValueError:
        pass
    # tau = +inf: never fires (= ptra); tau = -inf: always fires; a threshold among the scores: fires exactly above it
    C['gate_tau'] = inf
    m_g, st_g = PT.messages_from_pointer(C, rows[:4], 'ptrg', 1, 4, True, 't')
    assert m_g == m_a and st_g['none_rate'] == 0.0 and st_g['gate']['tau'] == 'inf'
    m_sa, _st = PT.messages_from_pointer(C, rows[:4], 'ptrsa', 1, 1, False, 't')
    m_sg, st_sg = PT.messages_from_pointer(C, rows[:4], 'ptrsg', 1, 1, True, 't')
    assert m_sg == m_sa and st_sg['sentences'] == 1
    C['gate_tau'] = -inf
    m_g, st_g = PT.messages_from_pointer(C, rows[:4], 'ptrg', 1, 4, True, 't')
    assert all(m == '(none)' for row in m_g for m in row) and st_g['none_rate'] == 1.0
    sc, un, ar = PT.gate_scores(C, rows[:4], 1, 't')
    assert len(sc) == len(un) == len(ar) == 4 * N and all(s <= 0.0 for s in sc) and PT.auroc(sc, un) == st_ptr['gate']['auroc']
    # second review round, R1 (b): the label is "this shard has no supporting sentence", read from the data (not from the code under test)
    assert un == [not rows[q]['sup'][j] for idx in M.chunks(list(range(4)), 2) for j in range(N) for q in idx] and 0 < sum(un) < len(un)
    tau = float(np.median(sc))
    C['gate_tau'] = tau
    for src, k_, ref in (('ptrg', 4, m_a), ('ptrsg', 1, m_sa)):
        m_g, st_g = PT.messages_from_pointer(C, rows[:4], src, 1, k_, True, 't')
        k, n_fire = 0, 0
        for idx in M.chunks(list(range(4)), 2):                             # the order of gate_scores: batch, sender, example
            for j in range(N):
                for q in idx:
                    assert m_g[j][q] == ('(none)' if sc[k] > tau else ref[j][q])
                    n_fire += int(sc[k] > tau)
                    k += 1
        assert 0 < n_fire < 4 * N and abs(st_g['none_rate'] - n_fire / (4 * N)) < 1e-12 and st_g['gate']['tau'] == tau
        # R1 (c): the fired_* statistics describe the gate that was used (the threshold), the argmax_* ones the most-likely-token gate
        f_inf = float(np.mean([s > tau for s, u in zip(sc, un) if not u]))
        f_un = float(np.mean([s > tau for s, u in zip(sc, un) if u]))
        a_inf = float(np.mean([x for x, u in zip(ar, un) if not u]))
        a_un = float(np.mean([x for x, u in zip(ar, un) if u]))
        g = st_g['gate']
        assert abs(g['fired_given_informed'] - f_inf) < 1e-12 and abs(g['fired_given_uninformed'] - f_un) < 1e-12
        assert abs(g['argmax_given_informed'] - a_inf) < 1e-12 and abs(g['argmax_given_uninformed'] - a_un) < 1e-12
        assert (f_inf, f_un) != (a_inf, a_un)
    # the threshold fitted on these slots reproduces their labels at least as well as the most-likely-token gate
    tau, acc = PT.fit_gate(sc, un)
    assert acc >= float(np.mean([a == u for a, u in zip(ar, un)])) - 1e-12 and acc >= max(np.mean(un), 1.0 - np.mean(un)) - 1e-12


def test_ptr2_cli_tiny():
    N = 3
    rows = T7.rows_for(8, N)
    with tempfile.TemporaryDirectory() as td:
        tr, va, fr = rows[:4], rows[4:6], rows[6:8]
        for r in va:
            r['id'] += 'v'
        for r in fr:
            r['id'] += 'f'
        paths = {}
        for name, rs in (('train', tr), ('val', va), ('fresh', fr)):
            paths[name] = os.path.join(td, f'{name}.jsonl')
            D.write_jsonl(paths[name], rs)
        c7 = ['--n-agents', str(N), '--seed', '5', '--train', paths['train'], '--val', paths['val'], '--fresh', paths['fresh'], '--tiny', '--allow-fallback-data', '--eval-batch', '2', '--gen-batch', '2',
              '--score-batch', '4', '--warmup', '1', '--log-every', '1', '--max-ctx-tokens', '400', '--k-ev', '4', '--budget', '8', '--max-new-tokens', '3', '--sel-layer', '1']
        runs = os.path.join(td, 'runs')
        ts, trv = os.path.join(runs, f'TSEND-N{N}-s5'), os.path.join(runs, f'TRECV-N{N}-s5')
        T7.run([L7RUNNER, '--job', 'tsend', '--out', ts, '--steps', '2', '--batch', '2', '--stage2-examples', '2'] + c7, td)
        T7.run([L7RUNNER, '--job', 'trecv', '--out', trv, '--tsend-from', ts, '--steps', '2', '--stage2-steps', '1', '--batch', '2'] + c7, td)
        base = ['--tsend-from', ts, '--trecv-from', trv, '--n-agents', str(N), '--seed', '5', '--train', paths['train'], '--val', paths['val'], '--fresh', paths['fresh'], '--tiny', '--allow-fallback-data',
                '--keep-preds', '--eval-batch', '2', '--gen-batch', '2', '--max-ctx-tokens', '400', '--k-ev', '4', '--budget', '8', '--max-new-tokens', '3', '--sel-layer', '1', '--ptr-layers', '0,1', '--select-n', '3']
        out = os.path.join(runs, f'PTR2-N{N}-s5')
        T7.run([os.path.join(HERE, 'l8_ptr.py'), '--out', out, '--configs', 'ptr/8,ptra/8,ptrs/1,ptrs/2,ptrsa/2,ptrq/8,b0win/8', '--skip-gen'] + base, td)
        s = json.load(open(os.path.join(out, 'summary.json')))
        assert s['complete'] and s['selection']['ptra/chosen'] == s['selection']['ptrs/chosen'] == s['selection']['ptrsa/chosen'] == s['selection']['ptr/chosen']
        assert not any(k.startswith(('ptra/k', 'ptrs/k', 'ptrsa/k')) for k in s['selection'])       # no layer search of their own
        for sp in ('val', 'fresh'):
            assert set(s[sp]) == {'ptr/k8', 'ptra/k8', 'ptrs/k1', 'ptrs/k2', 'ptrsa/k2', 'ptrq/k8', 'b0win/k8'}
            assert s[sp]['ptra/k8']['message']['none_rate'] == 0.0 and s[sp]['ptrsa/k2']['message']['none_rate'] == 0.0 and s[sp]['b0win/k8']['message']['none_rate'] == 0.0
            assert s[sp]['ptr/k8']['message']['none_rate'] == s[sp]['ptrs/k1']['message']['none_rate'] == s[sp]['ptrs/k2']['message']['none_rate']     # the same onset decision
            for k in ('ptrs/k1', 'ptrs/k2', 'ptrsa/k2'):
                m = s[sp][k]['message']
                assert m['sentences'] == int(k[-1]) and m['fallback_windows'] == 0 and m['sentence_span_exact'] == 100.0 and m['tokens_mean'] <= 8 + 1e-9      # cut to --budget
            assert 'sentences' not in s[sp]['ptr/k8']['message'] and s[sp]['ptr/k8']['message']['tokens_mean'] <= 8 + 1e-9
        pv = json.load(open(os.path.join(out, 'preds_val.json')))
        assert set(pv[0]['tops']) == set(s['val'])
        import subprocess
        r = subprocess.run([sys.executable, '-B', os.path.join(HERE, 'l8_ptr.py'), '--out', os.path.join(runs, 'bad'), '--configs', 'ptrs/1,b0win/8', '--skip-gen'] + base, capture_output=True, text=True, cwd=td,
                           env=dict(os.environ, CUDA_VISIBLE_DEVICES=''))
        assert r.returncode != 0 and 'add a ptr/<k> config' in (r.stdout + r.stderr)
        # the calibrated gate (appendix 8): one threshold per run, fitted on the selection questions, the same for ptrg and ptrsg
        out = os.path.join(runs, f'PTR2G-N{N}-s5')
        T7.run([os.path.join(HERE, 'l8_ptr.py'), '--out', out, '--configs', 'ptr/8,ptra/8,ptrg/8,ptrsa/1,ptrsg/1', '--skip-gen'] + base, td)
        s = json.load(open(os.path.join(out, 'summary.json')))
        gs = s['selection']['gate']
        assert s['complete'] and gs['n'] == 3 * N and 0.0 <= gs['accuracy'] <= 1.0 and gs['accuracy'] >= gs['argmax_accuracy'] - 1e-12
        assert s['selection']['ptrg/chosen'] == s['selection']['ptrsg/chosen'] == s['selection']['ptr/chosen']
        for sp in ('val', 'fresh'):
            assert set(s[sp]) == {'ptr/k8', 'ptra/k8', 'ptrg/k8', 'ptrsa/k1', 'ptrsg/k1'}
            for k in ('ptrg/k8', 'ptrsg/k1'):
                assert s[sp][k]['message']['gate']['tau'] == gs['tau']
            for k in ('ptr/k8', 'ptra/k8', 'ptrsa/k1'):
                assert s[sp][k]['message']['gate']['tau'] is None and s[sp][k]['message']['gate']['n'] == 2 * N
            assert s[sp]['ptrg/k8']['message']['none_rate'] == s[sp]['ptrsg/k1']['message']['none_rate']
            assert s[sp]['ptra/k8']['message']['gate']['auroc'] == s[sp]['ptr/k8']['message']['gate']['auroc']
        if gs['tau'] == 'inf':                                               # never fires: the calibrated gate is the ungated pointer
            pv = json.load(open(os.path.join(out, 'preds_val.json')))
            assert all(r_['tops']['ptrg/k8'] == r_['tops']['ptra/k8'] for r_ in pv)
