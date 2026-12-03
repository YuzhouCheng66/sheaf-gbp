"""test_l8_inj.py (Claude, 2026-12-03): CPU tests of the same-layer injection arms (D8-98 appendix 5).
python -B -m pytest scripts/claude_v342/test_l8_inj.py -q -p no:cacheprovider"""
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
import l8_inj as INJ  # noqa: E402
import l8_onset as L8  # noqa: E402
import test_l7_nagents as T7  # noqa: E402

RUNNER = os.path.join(HERE, 'l8_inj.py')
OWNRUNNER = os.path.join(HERE, 'l8_onset.py')


def _agent(rows, grad_ckpt):
    tiny = M.tiny_models(rows + [L8.TINY_WORDS], 5)
    m, t = tiny[M.TINY_NAMES[0]]
    return L7.AgentN.from_pretrained_objects(m, t, M.TINY_NAMES[0], lora=True, grad_ckpt=grad_ckpt)


def test_slot_plan_and_hooks():
    N, layers = 3, [1]
    rows = T7.rows_for(4, N)
    ag = _agent(rows, grad_ckpt=False)
    P = L7.Prompter(ag, N, 400, 4, 1)
    hint, post = ag.ids(L8.HINT), ag.ids(L8.SLOT_POST)
    pcs = L8.recv_pieces(ag, P, rows, 0, hint, post, target='answer')
    S, L = N - 1, len(layers)
    K = S * L
    st = INJ.InjState(ag.d_model, L, ag.embed.weight.detach().float().mean(0))
    # positions agree with Agent.assemble for both paddings
    for side, with_ans, pieces in (('right', True, pcs), ('left', False, [(p, s, []) for p, s, _ in pcs])):
        pos, T = INJ.slot_plan(pieces, S, L, side, with_ans, torch.device('cpu'))
        A = ag.assemble(pieces, st.soft(len(pieces), K), side)
        assert T == A['ids'].shape[1]
        for b in range(len(pieces)):
            want = [A['start'][b] + len(pieces[b][0]) + j for j in range(K)]
            assert pos[b].reshape(-1).tolist() == want
    inj = INJ.Injector(ag, layers)
    ag.add_role('lrecv', init_from='default')
    ag.use('lrecv')
    ag.eval()
    with torch.no_grad():
        base = float(ag.loss(pcs, st.soft(4, K))[0])
        pos, T = INJ.slot_plan(pcs, S, L, 'right', True, torch.device('cpu'))
        # 1 the receiver's own states at those positions: nothing changes
        A = ag.assemble(pcs, st.soft(4, K), 'right')
        out = ag.decoder(inputs_embeds=A['embeds'], attention_mask=A['mask'], output_hidden_states=True, use_cache=False)
        own = torch.stack([torch.stack([out.hidden_states[layers[li]][torch.arange(4), pos[:, s, li]] for li in range(L)], 1) for s in range(S)], 1)
        inj.set(pos, own, T)
        n0 = inj.n_patched
        same = float(ag.loss(pcs, st.soft(4, K))[0])
        assert inj.n_patched == n0 + L and abs(same - base) < 1e-5
        # 2 other vectors change the loss; 3 a plan of another shape is ignored; 4 no plan = the base model
        inj.set(pos, own + 3.0, T)
        assert abs(float(ag.loss(pcs, st.soft(4, K))[0]) - base) > 1e-4
        inj.set(pos, own + 3.0, T + 1)
        assert abs(float(ag.loss(pcs, st.soft(4, K))[0]) - base) < 1e-6
        inj.clear()
        assert abs(float(ag.loss(pcs, st.soft(4, K))[0]) - base) < 1e-6
        # 5 generation: only the full-prompt pass is patched, and the patch changes what is generated or at least fires once per layer
        gp = [(p, s, []) for p, s, _ in pcs]
        pos_g, T_g = INJ.slot_plan(gp, S, L, 'left', False, torch.device('cpu'))
        inj.set(pos_g, own, T_g)
        n1 = inj.n_patched
        ag.generate(gp, st.soft(4, K), 3)
        assert inj.n_patched == n1 + L
        inj.clear()
    inj.remove()
    try:
        INJ.Injector(ag, [ag.n_layers])
        raise AssertionError('the top layer must be refused')
    except ValueError:
        pass


def test_gradients_with_and_without_checkpointing():
    N, layers = 2, [1]
    rows = T7.rows_for(3, N)
    grads = []
    for ck in (False, True):
        torch.manual_seed(0)
        ag = _agent(rows, grad_ckpt=ck)
        P = L7.Prompter(ag, N, 400, 4, 1)
        st = INJ.InjState(ag.d_model, 1, ag.embed.weight.detach().float().mean(0))
        ag.inj_state = st
        inj = INJ.Injector(ag, layers)
        ag.add_role('lrecv', init_from='default')
        ag.use('lrecv', train=True)
        ag.train()
        pcs = L8.recv_pieces(ag, P, rows, 0, ag.ids(L8.HINT), ag.ids(L8.SLOT_POST), target='answer')
        pos, T = INJ.slot_plan(pcs, 1, 1, 'right', True, torch.device('cpu'))
        g = torch.Generator().manual_seed(1)
        H = torch.randn(3, 1, 1, ag.d_model, generator=g)
        inj.set(pos, H * st.gate[None, None, :, None], T)
        loss = ag.loss(pcs, st.soft(3, 1))[0]
        loss.backward()
        inj.clear()
        lora = [p for n, p in ag.named_parameters() if 'lora_' in n and '.lrecv.' in n and p.grad is not None]
        assert lora and st.gate.grad is not None and float(st.gate.grad.abs().sum()) > 0 and float(st.ph.grad.abs().sum()) > 0
        grads.append((float(loss), float(st.gate.grad[0]), float(sum(p.grad.abs().sum() for p in lora))))
        inj.remove()
    (l0, g0, s0), (l1, g1, s1) = grads
    assert abs(l0 - l1) < 1e-5 and abs(g0 - g1) < 1e-4 * max(1.0, abs(g0)) and abs(s0 - s1) < 1e-3 * max(1.0, s0)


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
                  '--gen-batch', '2', '--warmup', '1', '--log-every', '1', '--max-ctx-tokens', '400', '--k-ev', '4', '--max-new-tokens', '3', '--sel-layer', '1']
        runs = os.path.join(td, 'runs')
        own = os.path.join(runs, 'OWN')
        T7.run([OWNRUNNER, '--job', 'own', '--out', own, '--layers', '1,2'] + common, td)
        for arm, extra in (('onset', []), ('end', ['--answers-from', own])):
            out = os.path.join(runs, f'INJ-{arm}')
            T7.run([RUNNER, '--arm', arm, '--out', out, '--steps', '2', '--batch', '2', '--layers', '1', '--pre-n', '2'] + extra + common, td)
            s = json.load(open(os.path.join(out, 'summary.json')))
            assert s['job'] == 'inj' and s['arm'] == arm and s['prereg'] == 'D8-98' and s['train']['steps_done'] == 2 and s['train_complete']
            assert set(s['controls']) == {'shuf', 'none'} and set(s['pre']) == {'inject', 'none'} and s['channel']['interface'] == 'same-layer replacement'
            assert s['hooks_fired'] > 0 and len(s['gates']) == 1 and s['val']['n'] == 2 and len(s['val']['em_agent']) == N
            # review findings F1-F3: per-phase hook counts (1 layer, N receivers, one batch of 2 per evaluation), cache rate, empty-answer count
            h = s['hooks']
            assert h['val'] == N and h['fresh'] == N and h['shuf'] == N and h['none'] == 0 and h['pre'] == {'inject': N, 'none': 0} and h['train'] >= 2 * N
            assert s['val']['n_empty_sender_answers'] >= 0 and s['controls']['none']['n_empty_sender_answers'] == 0
            assert s['train']['sender_answers_cached_rate'] == (1.0 if arm == 'end' else None) and s['lr'] == {'lora': 1e-4, 'placeholder_and_gates': 1e-3}
            ck = torch.load(os.path.join(out, 'trainable.pt'), map_location='cpu', weights_only=False)
            assert ck['job'] == 'inj' and set(ck['inj']) == {'ph', 'gate'} and all('.lrecv.' in k for k in ck['state'])
            assert len(json.load(open(os.path.join(out, 'preds_val_shuf.json')))) == 2
        # the arm end refuses to run without the own-answer cache (review finding F2)
        try:
            INJ.main(['--arm', 'end', '--out', os.path.join(runs, 'INJ-end-nocache'), '--steps', '1', '--batch', '2', '--layers', '1'] + common)
            raise AssertionError('end without --answers-from must be refused')
        except SystemExit as e:
            assert 'answers-from' in str(e)
