"""test_l8_msg.py (Claude, 2026-12-03): CPU tests of the onset-message arms OMSG (D8-98 appendix 10).
python -B -m pytest scripts/claude_v342/test_l8_msg.py -q -p no:cacheprovider"""
import json
import os
import sys
import tempfile
import types

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import l1_data as D  # noqa: E402
import l1_model as M  # noqa: E402
import l7_nagents as L7  # noqa: E402
import l8_inj as INJ  # noqa: E402
import l8_msg as MSG  # noqa: E402
import l8_onset as L8  # noqa: E402
import l8_ptr as PT  # noqa: E402
import test_l7_nagents as T7  # noqa: E402

RUNNER = os.path.join(HERE, 'l8_msg.py')


def _ctx(rows, N, msg, layers=(1,), max_ctx=400, gen_batch=2, add_lrecv=True):
    """a tiny agent with four DIFFERENT adapters (default = B0, tsend, trecv, lrecv = copy of trecv) and the context dict of l8_msg"""
    tiny = M.tiny_models(rows + [L8.TINY_WORDS], 5)
    m, t = tiny[M.TINY_NAMES[0]]
    ag = L7.AgentN.from_pretrained_objects(m, t, M.TINY_NAMES[0], lora=True, grad_ckpt=False)
    ag.add_role('tsend')
    ag.add_role('trecv')
    g = torch.Generator().manual_seed(3)
    with torch.no_grad():
        for n, p in ag.named_parameters():
            if 'lora_B' in n:                                                 # PEFT starts lora_B at 0 (= the base model): make the roles differ
                p.copy_(0.05 * torch.randn(p.shape, generator=g))
    if add_lrecv:
        assert ag.add_role('lrecv', init_from='trecv') > 0
    P = L7.Prompter(ag, N, max_ctx, 4, 1)
    st = INJ.InjState(ag.d_model, len(layers), ag.embed.weight.detach().float().mean(0))
    ag.inj_state = st
    inj = INJ.Injector(ag, list(layers))
    a = types.SimpleNamespace(msg=msg, ptr_layer=1, k_win=4, gen_batch=gen_batch, max_new_tokens=3, budget=8, lr_recv=1e-4, lr_proj=1e-3, warmup=1, weight_decay=0.0, clip=1.0,
                              log_every=1, batch=2, seed=5)
    return dict(args=a, ag=ag, P=P, N=N, K=(N - 1) * len(layers), layers=list(layers), inj=inj, state=st, deadline=None, soft_stop=None, device=torch.device('cpu'),
                log=lambda *x: None)


def _role(ag, name):
    return {n: p.detach().clone() for n, p in ag.named_parameters() if 'lora_' in n and f'.{name}.' in n}


def test_windows_and_prompt():
    N = 3
    rows = T7.rows_for(6, N)
    C = _ctx(rows, N, 'wi', gen_batch=4)
    ag, P, K = C['ag'], C['P'], C['K']
    # the receiver starts as the text receiver, not as B0
    lr, tr, b0 = _role(ag, 'lrecv'), _role(ag, 'trecv'), _role(ag, 'default')
    assert lr and all(torch.equal(v, tr[k.replace('.lrecv.', '.trecv.')]) for k, v in lr.items())
    assert any(not torch.equal(v, b0[k.replace('.lrecv.', '.default.')]) for k, v in lr.items())
    # 1 the windows are the zero-training pointer messages ptr/k of l8_ptr, gate included
    texts, gated = MSG.window_msgs(C, rows[:4])
    ref, _st = PT.messages_from_pointer(C, rows[:4], 'ptr', 1, 4, True, 't')
    assert texts == [[ref[j][q] for q in range(4)] for j in range(N)] and len(texts) == N and all(len(t) == 4 for t in texts)
    assert all(t and t != '(none)' for row, g in zip(texts, gated) for t, x in zip(row, g) if not x)
    none_id = ag.ids(PT.NONE_TEXT)[0]

    class Boost(torch.nn.Module):
        def __init__(self, base):
            super().__init__()
            self.base = base

        def forward(self, h):
            lg = self.base(h).clone()
            lg[..., none_id] = lg.max() + 50.0
            return lg

    keep = ag.lm_head
    try:
        ag.lm_head = Boost(keep)
        t2, g2 = MSG.window_msgs(C, rows[:4])
        r2, _st = PT.messages_from_pointer(C, rows[:4], 'ptr', 1, 4, True, 't')
    finally:
        ag.lm_head = keep
    assert all(x == '(none)' for row in t2 for x in row) and all(all(g) for g in g2) and t2 == [[r2[j][q] for q in range(4)] for j in range(N)]
    # 2 the prompt is the text receiver's prompt (same pieces when nothing has to be shortened), with the messages of the OTHER agents
    for i in range(N):
        pcs = MSG.recv_pieces(C, rows[:4], i, texts, target='answer')
        m = [{j: texts[j][b] for j in range(N) if j != i} for b in range(4)]
        want = P.pieces(rows[:4], i, 'treceiver', target='answer', msgs=m)
        assert [tuple(map(list, p)) for p in pcs] == [tuple(map(list, p)) for p in want]
        marks = ['yes', 'no', 'verdict']                                         # one marker word per sender (the tiny tokenizer drops digits)
        for b, (pre, _s, _a) in enumerate(MSG.recv_pieces(C, rows[:4], i, [[marks[j]] * 4 for j in range(N)])):
            words = ag.tok.decode(pre, skip_special_tokens=True).lower().split()
            assert words.count('says') == N - 1 and [w for w in words if w in marks] == [marks[j] for j in range(N) if j != i]
        # 3 the placeholders sit between the message lines and the question, for both paddings
        for side, with_ans, pieces in (('right', True, pcs), ('left', False, [(p, s, []) for p, s, _ in pcs])):
            pos, T = INJ.slot_plan(pieces, N - 1, len(C['layers']), side, with_ans, torch.device('cpu'))
            A = ag.assemble(pieces, C['state'].soft(4, K), side)
            assert T == A['ids'].shape[1]
            for b in range(4):
                assert pos[b].reshape(-1).tolist() == [A['start'][b] + len(pieces[b][0]) + q for q in range(K)]
    # 4 a tight context: the own documents are shortened until the prompt AND the K placeholders fit
    C2 = _ctx(rows, N, 'wi', max_ctx=70)
    t3, _g = MSG.window_msgs(C2, rows[:4])
    n_short, rooms, keep_fit = 0, [], L7.fit_pieces
    try:                                                                        # the budget handed to fit_pieces is max_ctx MINUS the K placeholders
        L7.fit_pieces = lambda ag_, ex, i_, build, room, tgt=None: (rooms.append(room), keep_fit(ag_, ex, i_, build, room, tgt))[1]
        for i in range(N):
            for p, s, _a in MSG.recv_pieces(C2, rows[:4], i, t3):
                assert len(p) + C2['K'] + len(s) <= 70
                n_short += 1
    finally:
        L7.fit_pieces = keep_fit
    assert n_short == 4 * N and sum(v for k, v in C2['P'].trunc.items() if k) > 0 and C2['K'] == 2 and rooms == [70 - C2['K']] * (4 * N)
    C['inj'].remove()
    C2['inj'].remove()


def test_injection_reaches_the_receiver():
    """end to end for one receiver pass: at the placeholder of (sender j, layer l) the receiver's residual stream after block l IS
    sender j's onset state of layer l times the gate; the senders are the other agents in ascending order"""
    N, layers = 3, [1]                                                       # the tiny model has two blocks: only layer 1 can be injected
    rows = T7.rows_for(4, N)
    C = _ctx(rows, N, 'wi', layers=layers)
    ag, st, inj, K, L = C['ag'], C['state'], C['inj'], C['K'], len(layers)
    with torch.no_grad():
        st.gate.copy_(torch.tensor([0.5]))
    seen = {}
    def watch(l):
        def hook(_m, _i, out):                                                  # registered after the Injector's hook: sees the patched output; returns nothing
            if l not in seen:                                                   # the first pass of a generation is the full prompt
                seen[l] = (out[0] if isinstance(out, (tuple, list)) else out).detach().clone()
        return hook

    hooks = [ag.decoder.layers[l - 1].register_forward_hook(watch(l)) for l in layers]
    try:
        with torch.no_grad():
            texts, _g = MSG.window_msgs(C, rows)
            Hs = MSG.onset_states(C, rows)
            assert len(Hs) == N and tuple(Hs[0].shape) == (4, L, ag.d_model)
            for j in range(N):                                                   # the states are INJ-ONSET's: B0 + own prompt, last prompt position
                want, _info = L8.sender_states(ag, C['P'], rows, j, 'onset', layers, 3)
                assert torch.allclose(Hs[j], want, atol=1e-6)
            ag.use('lrecv')
            ag.eval()
            for i in range(N):
                seen.clear()
                pcs = MSG.recv_pieces(C, rows, i, texts)
                pos, T = INJ.slot_plan(pcs, N - 1, L, 'left', False, torch.device('cpu'))
                inj.set(pos, L8.stack_others(Hs, i) * st.gate[None, None, :, None], T)
                ag.generate(pcs, st.soft(4, K), 1)
                inj.clear()
                others = [j for j in range(N) if j != i]
                for li, l in enumerate(layers):
                    for s, j in enumerate(others):
                        got = seen[l][torch.arange(4), pos[:, s, li]]
                        assert torch.allclose(got.float(), Hs[j][:, li] * float(st.gate[li]), atol=1e-5)
            # the evaluation loop hands the Injector the same thing: the other senders' states TIMES THE GATE, for every batch and receiver
            sets, keep_set = [], inj.set
            inj.set = lambda pos_, H, T_: (sets.append(H.detach().clone()), keep_set(pos_, H, T_))[1]
            try:
                MSG.eval_msg(C, rows, 'v')                                       # gen_batch 2: two batches of two questions
            finally:
                del inj.set
            assert len(sets) == 2 * N
            for c, H in enumerate(sets):
                bi, i = divmod(c, N)
                want = L8.stack_others([h[2 * bi:2 * bi + 2] for h in Hs], i) * 0.5
                assert H.shape == want.shape and torch.allclose(H.float(), want, atol=1e-4) and not torch.allclose(H.float(), 2 * want, atol=1e-2)
    finally:
        for h in hooks:
            h.remove()
        inj.remove()


def test_arms_and_controls():
    N = 3
    rows = T7.rows_for(9, N)
    C = _ctx(rows, N, 'wi')
    a, L, n = C['args'], len(C['layers']), len(rows)
    nb = len(list(M.chunks(list(range(n)), a.gen_batch)))
    ag = C['ag']
    active, keep_gen = [], ag.generate                                          # every generation runs on the receiver lrecv, in evaluation mode
    ag.generate = lambda *x, **k: (active.append((ag.active, bool(ag.training))), keep_gen(*x, **k))[1]
    try:
        r_inj, p_inj = MSG.eval_msg(C, rows, 'v')
        r_none, p_none = MSG.eval_msg(C, rows, 'v', control='none')
        r_shuf, _p = MSG.eval_msg(C, rows, 'v', control='shuf')
    finally:
        del ag.generate
    assert len(active) == 3 * N * nb and set(active) == {('lrecv', False)}
    assert r_inj['hooks_fired'] == L * N * nb and r_shuf['hooks_fired'] == L * N * nb and r_none['hooks_fired'] == 0
    assert r_inj['injected'] and r_shuf['injected'] and not r_none['injected'] and r_inj['message']['state_bytes_fp16'] == L * C['ag'].d_model * 2
    assert r_none['message']['state_bytes_fp16'] == 0 and 0.0 <= r_inj['message']['window_none_rate'] <= 1.0 and r_inj['n'] == n
    assert sum(v['n'] for v in r_inj['em_by_bucket'].values()) == n * N and [r['id'] for r in p_inj] == [r['id'] for r in rows]
    # the arm w = the arm wi without injection, on the same weights; it takes no control
    a.msg = 'w'
    r_w, p_w = MSG.eval_msg(C, rows, 'v')
    assert r_w['hooks_fired'] == 0 and not r_w['injected'] and [r['tops'] for r in p_w] == [r['tops'] for r in p_none]
    for c in ('shuf', 'none'):
        try:
            MSG.eval_msg(C, rows, 'v', control=c)
            raise AssertionError('the arm w must refuse an injection control')
        except ValueError:
            pass
    # shuf: the STATES come from the question 7 places later, the WINDOWS from the question itself
    a.msg = 'wi'
    calls = dict(win=[], st=[])
    keep_w, keep_s = MSG.window_msgs, MSG.onset_states
    try:
        MSG.window_msgs = lambda C_, batch: (calls['win'].append([ex['id'] for ex in batch]), keep_w(C_, batch))[1]
        MSG.onset_states = lambda C_, batch: (calls['st'].append([ex['id'] for ex in batch]), keep_s(C_, batch))[1]
        MSG.eval_msg(C, rows, 'v', control='shuf')
        ids = [r['id'] for r in rows]
        assert [x for b in calls['win'] for x in b] == ids and [x for b in calls['st'] for x in b] == [ids[(k + 7) % n] for k in range(n)]
        calls['win'].clear(), calls['st'].clear()
        MSG.eval_msg(C, rows, 'v')
        assert [x for b in calls['win'] for x in b] == ids and [x for b in calls['st'] for x in b] == ids
        calls['st'].clear()
        MSG.eval_msg(C, rows, 'v', control='none')
        assert calls['st'] == []
    finally:
        MSG.window_msgs, MSG.onset_states = keep_w, keep_s
    C['inj'].remove()


def test_training_touches_only_the_receiver():
    N = 3
    rows = T7.rows_for(6, N)
    ids_seen = {}
    for msg in ('wi', 'w'):
        C = _ctx(rows, N, msg)
        ag, st, L = C['ag'], C['state'], len(C['layers'])
        before = {r: _role(ag, r) for r in ('default', 'tsend', 'trecv', 'lrecv')}
        ph0 = st.ph.detach().clone()
        seen = []

        def stream(seen=seen):
            for batch in M.batch_stream(rows, 2, 8):
                seen.append([ex['id'] for ex in batch])
                yield batch

        calls = dict(win=[], st=[])
        keep_w, keep_s = MSG.window_msgs, MSG.onset_states
        try:                                                                    # windows and states are those of the batch being trained on
            MSG.window_msgs = lambda C_, batch: (calls['win'].append([ex['id'] for ex in batch]), keep_w(C_, batch))[1]
            MSG.onset_states = lambda C_, batch: (calls['st'].append([ex['id'] for ex in batch]), keep_s(C_, batch))[1]
            tr = MSG.train_msg(C, stream(), 3, f't/{msg}')
        finally:
            MSG.window_msgs, MSG.onset_states = keep_w, keep_s
        assert calls['win'] == seen[:3] and calls['st'] == (seen[:3] if msg == 'wi' else [])
        ids_seen[msg] = seen[:3]
        after = {r: _role(ag, r) for r in before}
        assert tr['steps_done'] == 3 and tr['complete'] and tr['loss_first100'] is not None
        for r in ('default', 'tsend', 'trecv'):                                 # the senders and the text receiver are never trained
            assert all(torch.equal(v, after[r][k]) for k, v in before[r].items())
        assert any(not torch.equal(v, after['lrecv'][k]) for k, v in before['lrecv'].items()) and not torch.equal(ph0, st.ph.detach())
        assert all(not p.requires_grad for n_, p in ag.named_parameters() if 'lora_' in n_)        # left in evaluation state
        if msg == 'wi':
            assert tr['hooks_fired'] >= 3 * N * L and not torch.equal(st.gate.detach(), torch.ones(L))
        else:
            assert tr['hooks_fired'] == 0 and torch.equal(st.gate.detach(), torch.ones(L)) and not st.gate.requires_grad
        C['inj'].remove()
    assert ids_seen['wi'] == ids_seen['w'] and len(ids_seen['w']) == 3


def test_job_starts_from_the_text_receiver():
    """job_msg with zero steps: the saved receiver is exactly TRECV (not B0), both arms read the same batches of the same stream"""
    N = 3
    rows = T7.rows_for(6, N)
    with tempfile.TemporaryDirectory() as td:
        for msg in ('w', 'wi'):
            C = _ctx(rows, N, msg, add_lrecv=False)
            ag, a = C['ag'], C['args']
            a.out, a.pre_n, a.steps, a.keep_preds = os.path.join(td, msg), 2, 0, True
            os.makedirs(a.out)
            C.update(train=rows, val=rows[:2], fresh=rows[2:4])
            res = MSG.job_msg(C)
            lr, tr, b0 = _role(ag, 'lrecv'), _role(ag, 'trecv'), _role(ag, 'default')
            assert lr and all(torch.equal(v, tr[k.replace('.lrecv.', '.trecv.')]) for k, v in lr.items())
            assert any(not torch.equal(v, b0[k.replace('.lrecv.', '.default.')]) for k, v in lr.items())
            ck = torch.load(os.path.join(a.out, 'trainable.pt'), map_location='cpu', weights_only=False)
            assert all(torch.equal(v, lr[k]) for k, v in ck['state'].items()) and len(ck['state']) == len(lr) and ck['msg'] == msg
            assert res['train']['steps_done'] == 0 and res['train_complete'] and set(res['pre']) == ({'inject', 'none'} if msg == 'wi' else {'none'})
            # zero steps: the final evaluation of the first questions equals the reading before training
            want = res['pre']['inject' if msg == 'wi' else 'none']
            assert res['val']['em'] == want['em'] and res['val']['hooks_fired'] == want['hooks_fired']
            C['inj'].remove()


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
                  '--gen-batch', '2', '--warmup', '1', '--log-every', '1', '--max-ctx-tokens', '400', '--k-ev', '4', '--max-new-tokens', '3', '--sel-layer', '1',
                  '--steps', '2', '--batch', '2', '--layers', '1', '--pre-n', '2', '--k-win', '4']
        runs = os.path.join(td, 'runs')
        for msg in MSG.MSG_ARMS:
            out = os.path.join(runs, f'OMSG-{msg}')
            T7.run([RUNNER, '--msg', msg, '--out', out, '--ptr-layer', '1'] + common, td)
            s = json.load(open(os.path.join(out, 'summary.json')))
            assert s['job'] == 'omsg' and s['msg'] == msg and s['prereg'] == 'D8-98' and s['train']['steps_done'] == 2 and s['train_complete'] and s['complete']
            assert s['val']['n'] == 2 and len(s['val']['em_agent']) == N and s['channel']['sender_decode_steps'] == 0 and s['channel']['window'] == dict(source='ptr', k=4, layer=1, gate=s['channel']['window']['gate'])
            assert s['lr'] == {'lora': 1e-4, 'placeholder_and_gates': 1e-3} and 'l8_msg.py' in s['scripts_sha'] and 'l8_ptr.py' in s['scripts_sha'] and 'l8_inj.py' in s['scripts_sha']
            h = s['hooks']
            if msg == 'wi':                                                     # 1 layer, N receivers, one batch of 2 per evaluation
                assert set(s['controls']) == {'shuf', 'none'} and set(s['pre']) == {'inject', 'none'} and len(s['gates']) == 1
                assert h['val'] == N and h['fresh'] == N and h['shuf'] == N and h['none'] == 0 and h['pre'] == {'inject': N, 'none': 0} and h['train'] >= 2 * N
                assert s['channel']['interface'] == 'same-layer replacement' and s['channel']['vectors_per_sender'] == 1 and s['channel']['sender_forward_passes'] == 2
                assert len(json.load(open(os.path.join(out, 'preds_val_shuf.json')))) == 2
            else:
                assert s['controls'] == {} and set(s['pre']) == {'none'} and s['gates'] is None and s['hooks_fired'] == 0
                assert h['val'] == 0 and h['fresh'] == 0 and h['pre'] == {'none': 0} and h['train'] == 0
                assert s['channel']['interface'] is None and s['channel']['state_bytes_fp16'] == 0 and s['channel']['sender_forward_passes'] == 1
                assert not os.path.exists(os.path.join(out, 'preds_val_shuf.json'))
            ck = torch.load(os.path.join(out, 'trainable.pt'), map_location='cpu', weights_only=False)
            assert ck['job'] == 'omsg' and ck['msg'] == msg and set(ck['inj']) == {'ph', 'gate'} and all('.lrecv.' in k for k in ck['state'])
            assert len(json.load(open(os.path.join(out, 'preds_val.json')))) == 2 and len(json.load(open(os.path.join(out, 'preds_fresh.json')))) == 2
        # refusals: no arm, no pointer layer, an existing summary
        for bad, word in ((['--out', os.path.join(runs, 'X1'), '--ptr-layer', '1'], 'msg'), (['--msg', 'w', '--out', os.path.join(runs, 'X2')], 'ptr-layer'),
                          (['--msg', 'w', '--out', os.path.join(runs, 'OMSG-w'), '--ptr-layer', '1'], 'never overwrite')):
            try:
                MSG.main(bad + common)
                raise AssertionError(f'{bad[:2]} must be refused')
            except SystemExit as e:
                assert word in str(e)
