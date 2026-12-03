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
