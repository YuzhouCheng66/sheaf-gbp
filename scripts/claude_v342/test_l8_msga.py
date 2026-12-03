"""test_l8_msga.py (Claude, 2026-12-03): CPU tests of the onset-message arm WA = pointer window + answer text (D8-98 appendix 13).
python -B -m pytest scripts/claude_v342/test_l8_msga.py -q -p no:cacheprovider"""
import json
import os
import sys
import tempfile

# These tests never need the network: if a guard of the CLI is broken, a formal-looking call must fail at once instead of fetching a model.
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'

import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import l1_data as D  # noqa: E402
import l1_model as M  # noqa: E402
import l7_nagents as L7  # noqa: E402
import l8_msg as MSG  # noqa: E402
import l8_msga as WA  # noqa: E402
import test_l7_nagents as T7  # noqa: E402
import test_l8_msg as TM  # noqa: E402

RUNNER = os.path.join(HERE, 'l8_msga.py')


def _ctx(rows, N, **kw):
    C = TM._ctx(rows, N, 'w', **kw)
    C['wa'] = WA.new_stats()
    return C


class fake_greedy:
    """replaces l7_nagents.greedy while active: the answer of sender j to a question is a string that names both (so that every
    message can be traced); records the adapter, the mode and the rows (sender, question) of every call; checks that the prompts are
    the OWN prompts in sender-major order. `empty`: ids answered with ''. The reported decoding steps are arbitrary but traceable."""

    def __init__(self, C, empty=()):
        self.C, self.calls, self.empty = C, [], set(empty)

    def answer(self, j, ex):
        return '' if ex['id'] in self.empty else f'ans-{j}-{ex["id"]} of two words'

    def steps(self, j, ex):
        return 1 if ex['id'] in self.empty else 2 + (j + sum(map(ord, ex['id']))) % 3

    def __enter__(self):
        self.keep = L7.greedy
        ag, P, N = self.C['ag'], self.C['P'], self.C['N']

        def greedy(ag_, pieces, role, max_new, want_logits=False):
            pieces = [tuple(map(list, p)) for p in pieces]
            batch = self.batch
            allrows = [(j, ex, tuple(map(list, p))) for j in range(N) for ex, p in zip(batch, P.pieces(batch, j, 'own'))]
            want = allrows[self.pos:self.pos + len(pieces)]                      # own_answers asks sender 0's questions, then sender 1's, ...
            assert len(pieces) > 0 and len(want) == len(pieces), 'more prompts than senders x questions'
            assert pieces == [w[2] for w in want], 'the answers must come from the OWN prompt of sender j'
            self.pos += len(pieces)
            self.calls.append(dict(role=role, active=ag.active, training=bool(ag.training), max_new=max_new, rows=[(j, ex['id']) for j, ex, _ in want]))
            return [self.answer(j, ex) for j, ex, _ in want], dict(steps=[self.steps(j, ex) for j, ex, _ in want])

        L7.greedy = greedy
        self.keep_own = WA.own_answers

        def own(C, batch):
            self.batch, self.pos = batch, 0
            return self.keep_own(C, batch)

        WA.own_answers = own
        return self

    def __exit__(self, *exc):
        L7.greedy, WA.own_answers = self.keep, self.keep_own
        return False


def test_messages():
    N = 3
    rows = T7.rows_for(9, N)
    C = _ctx(rows, N, gen_batch=4)
    batch = rows[:4]
    wins, gated = MSG.window_msgs(C, batch)
    # noa: exactly the message of the arm w
    assert WA.messages(C, batch, 'noa') == (wins, gated) and C['wa']['n_answers'] == 0
    with fake_greedy(C, empty={rows[1]['id']}) as fg:
        # a: "<window> Answer: <answer of the same sender to the same question>", "(none)" for an empty answer; the windows are untouched
        texts, g2 = WA.messages(C, batch, 'a')
        assert g2 == gated and len(texts) == N and all(len(t) == 4 for t in texts)
        for j in range(N):
            for b, ex in enumerate(batch):
                want = f'{wins[j][b]} Answer: ' + ('(none)' if b == 1 else fg.answer(j, ex))
                assert b == 1 or len(fg.answer(j, ex).split()) > 1               # more than one word: nothing may cut the answer short
                assert texts[j][b] == want and texts[j][b].startswith(wins[j][b] + ' Answer: ')
        # the answers are B0's (adapter default), generated in evaluation mode with the answer budget; the N * B prompts go in chunks of
        # gen_batch rows, sender-major
        allrows = [(j, ex['id']) for j in range(N) for ex in batch]
        assert [r for c in fg.calls for r in c['rows']] == allrows and [len(c['rows']) for c in fg.calls] == [4, 4, 4]
        assert all(c['role'] == 'default' and c['active'] == 'default' and not c['training'] and c['max_new'] == C['args'].max_new_tokens for c in fg.calls)
        st = C['wa']
        assert st['n_answers'] == N * 4 and st['n_empty'] == N and st['answer_s'] > 0 and st['gen_calls'] == 3
        assert st['decode_steps'] == sum(fg.steps(j, ex) for j in range(N) for ex in batch)      # the steps the generator reports, row by row
        assert st['answer_chars'] == sum(len(fg.answer(j, ex)) for j in range(N) for ex in batch)
        # a chunk size that cuts across the senders: the same messages
        C['args'].gen_batch = 5
        fg.calls.clear()
        t5, g5 = WA.messages(C, batch, 'a')
        assert (t5, g5) == (texts, gated) and [len(c['rows']) for c in fg.calls] == [5, 5, 2] and [r for c in fg.calls for r in c['rows']] == allrows
        C['args'].gen_batch = 4
        # shufa: the same sender's answer to ANOTHER question; the windows are still those of the question itself
        n = len(rows)
        src_of = {ex['id']: rows[(k + 7) % n] for k, ex in enumerate(rows)}
        fg.calls.clear()
        t3, g3 = WA.messages(C, batch, 'shufa', src_of)
        assert g3 == gated
        for j in range(N):
            for b, ex in enumerate(batch):
                other = src_of[ex['id']]
                assert other['id'] != ex['id'] and t3[j][b] == f'{wins[j][b]} Answer: ' + (fg.answer(j, other) or '(none)')
        assert [r for c in fg.calls for r in c['rows']] == [(j, src_of[ex['id']]['id']) for j in range(N) for ex in batch]
    try:
        WA.messages(C, batch, 'x')
        raise AssertionError('an unknown mode must be refused')
    except ValueError:
        pass
    C['inj'].remove()


def test_eval_and_controls():
    N = 3
    rows = T7.rows_for(9, N)
    C = _ctx(rows, N)
    a, ag, n = C['args'], C['ag'], len(rows)
    nb = len(list(M.chunks(list(range(n)), a.gen_batch)))
    seen = dict(texts=[], ids=[], active=[])
    keep_rp, keep_gen, keep_wm = MSG.recv_pieces, ag.generate, MSG.window_msgs

    def rp(C_, batch, i, texts, target=None):
        if i == 0:
            seen['texts'].append([list(t) for t in texts])
            seen['ids'].append([ex['id'] for ex in batch])
        return keep_rp(C_, batch, i, texts, target)

    ag.generate = lambda *x, **k: (seen['active'].append((ag.active, bool(ag.training))), keep_gen(*x, **k))[1]
    MSG.recv_pieces = rp
    try:
        with fake_greedy(C) as fg:
            out = {}
            for c in (None, 'shufa', 'noa'):
                for k in seen:
                    seen[k].clear()
                res, recs = WA.eval_wa(C, rows, 'v', control=c)
                out[c] = (res, recs)
                assert MSG.window_msgs is keep_wm                                # the message function of l8_msg is restored after every call
                assert [x for b in seen['ids'] for x in b] == [r['id'] for r in rows] == [r['id'] for r in recs]
                assert len(seen['active']) == N * nb and set(seen['active']) == {('lrecv', False)}      # only the receiver generates here
                assert res['hooks_fired'] == 0 and not res['injected'] and res['control'] == c and res['message']['state_bytes_fp16'] == 0 and res['n'] == n
                k0 = 0
                for texts, ids in zip(seen['texts'], seen['ids']):               # what the receivers were given, batch by batch
                    batch = rows[k0:k0 + len(ids)]
                    wins, _g = WA.WINDOW_MSGS(C, batch)
                    for j in range(N):
                        for b, ex in enumerate(batch):
                            src = rows[(k0 + b + 7) % n] if c == 'shufa' else ex
                            assert texts[j][b] == (wins[j][b] if c == 'noa' else f'{wins[j][b]} Answer: {fg.answer(j, src)}')
                    k0 += len(ids)
                an = res['answers']
                assert an['mode'] == (c or 'a') and an['n'] == (0 if c == 'noa' else N * n) and an['empty_rate'] == 0.0
                assert (an['decode_steps_mean'] > 1) == (c != 'noa')
                assert an['gen_calls'] == (0 if c == 'noa' else sum(-(-N * len(idx) // a.gen_batch) for idx in M.chunks(list(range(n)), a.gen_batch)))
                # every record keeps the answers that were in the lines (those of the other question under shufa), nothing under noa
                for k, r in enumerate(recs):
                    src = rows[(k + 7) % n] if c == 'shufa' else rows[k]
                    assert r['sent'] == (None if c == 'noa' else [fg.answer(j, src) for j in range(N)])
            # an exception inside the loop still restores the message function
            MSG.recv_pieces = lambda *x, **k: (_ for _ in ()).throw(RuntimeError('boom'))
            try:
                WA.eval_wa(C, rows, 'v')
                raise AssertionError('the exception must come through')
            except RuntimeError as e:
                assert 'boom' in str(e) and MSG.window_msgs is keep_wm
            MSG.recv_pieces = rp
    finally:
        MSG.recv_pieces = keep_rp
        del ag.generate
    # noa on these weights is the arm w of l8_msg (same records)
    r_w, p_w = MSG.eval_msg(C, rows, 'v')
    assert [r['tops'] for r in p_w] == [r['tops'] for r in out['noa'][1]] and r_w['em'] == out['noa'][0]['em']
    for bad in ('shuf', 'none', 'x'):
        try:
            WA.eval_wa(C, rows, 'v', control=bad)
            raise AssertionError('unknown controls must be refused')
        except ValueError:
            pass
    a.msg = 'wi'                                                               # the loops must be those of the arm w: never an injection
    for fn in (lambda: WA.eval_wa(C, rows, 'v'), lambda: WA.train_wa(C, iter([]), 0, 't')):
        try:
            fn()
            raise AssertionError('msg wi must be refused')
        except ValueError:
            pass
    C['inj'].remove()


def test_training_touches_only_the_receiver():
    N = 3
    rows = T7.rows_for(6, N)
    C = _ctx(rows, N)
    ag, st, L = C['ag'], C['state'], len(C['layers'])
    before = {r: TM._role(ag, r) for r in ('default', 'tsend', 'trecv', 'lrecv')}
    ph0 = st.ph.detach().clone()
    seen, calls = [], []

    def stream():
        for batch in M.batch_stream(rows, 2, 8):
            seen.append([ex['id'] for ex in batch])
            yield batch

    keep_m, keep_g, keep_wm = WA.messages, L7.greedy, MSG.window_msgs
    modes = []
    WA.messages = lambda C_, batch, mode, src_of=None: (calls.append(([ex['id'] for ex in batch], mode, src_of)), keep_m(C_, batch, mode, src_of))[1]
    L7.greedy = lambda ag_, pieces, role, max_new, want_logits=False: (modes.append((role, bool(ag_.training))), keep_g(ag_, pieces, role, max_new, want_logits))[1]
    try:
        tr = WA.train_wa(C, stream(), 3, 't/wa')
    finally:
        WA.messages, L7.greedy = keep_m, keep_g
    assert MSG.window_msgs is keep_wm
    assert [c[0] for c in calls] == seen[:3] and all(c[1] == 'a' and c[2] is None for c in calls)       # window + answer of the batch being trained on
    assert len(modes) == 3 * N and set(modes) == {('default', False)}                                    # B0 answers, generated in evaluation mode
    after = {r: TM._role(ag, r) for r in before}
    assert tr['steps_done'] == 3 and tr['complete'] and tr['answers']['n'] == 3 * N * 2 and tr['hooks_fired'] == 0
    for r in ('default', 'tsend', 'trecv'):
        assert all(torch.equal(v, after[r][k]) for k, v in before[r].items())
    assert any(not torch.equal(v, after['lrecv'][k]) for k, v in before['lrecv'].items()) and not torch.equal(ph0, st.ph.detach())
    assert torch.equal(st.gate.detach(), torch.ones(L)) and not st.gate.requires_grad
    assert all(not p.requires_grad for n_, p in ag.named_parameters() if 'lora_' in n_)
    # the same batches as the arms w / wi of l8_msg (stream seed + 3 at job level is checked in the CLI test through the config)
    C2 = TM._ctx(rows, N, 'w')
    seen2 = []

    def stream2():
        for batch in M.batch_stream(rows, 2, 8):
            seen2.append([ex['id'] for ex in batch])
            yield batch

    MSG.train_msg(C2, stream2(), 3, 't/w')
    assert seen2[:3] == seen[:3]
    C['inj'].remove()
    C2['inj'].remove()


def test_job_starts_from_the_text_receiver():
    N = 3
    rows = T7.rows_for(6, N)
    with tempfile.TemporaryDirectory() as td:
        C = TM._ctx(rows, N, 'w', add_lrecv=False)
        C['wa'] = WA.new_stats()
        ag, a = C['ag'], C['args']
        a.out, a.pre_n, a.steps, a.keep_preds = os.path.join(td, 'wa'), 2, 0, True
        os.makedirs(a.out)
        C.update(train=rows, val=rows[:2], fresh=rows[2:4])
        streams = []
        keep_bs = M.batch_stream
        M.batch_stream = lambda exs, bsz, seed: (streams.append((len(exs), bsz, seed)), keep_bs(exs, bsz, seed))[1]
        evals, keep_ev = [], WA.eval_wa
        WA.eval_wa = lambda C_, exs, label, control=None: (evals.append((label, control, [ex['id'] for ex in exs])), keep_ev(C_, exs, label, control))[1]
        try:
            res = WA.job_wa(C)
        finally:
            M.batch_stream, WA.eval_wa = keep_bs, keep_ev
        assert streams == [(len(rows), a.batch, a.seed + 3)]                       # the batch stream of the arms w / wi, over the TRAIN questions
        v_ids, f_ids = [r['id'] for r in rows[:2]], [r['id'] for r in rows[2:4]]
        assert evals == [('pre/answer', None, v_ids), ('pre/noa', 'noa', v_ids), ('val', None, v_ids), ('fresh', None, f_ids), ('val/shufa', 'shufa', v_ids), ('val/noa', 'noa', v_ids)]
        for f, ids in (('preds_val.json', v_ids), ('preds_fresh.json', f_ids), ('preds_val_shufa.json', v_ids), ('preds_val_noa.json', v_ids)):
            assert [r['id'] for r in json.load(open(os.path.join(a.out, f)))] == ids
        lr, tr, b0 = TM._role(ag, 'lrecv'), TM._role(ag, 'trecv'), TM._role(ag, 'default')
        assert lr and all(torch.equal(v, tr[k.replace('.lrecv.', '.trecv.')]) for k, v in lr.items())
        assert any(not torch.equal(v, b0[k.replace('.lrecv.', '.default.')]) for k, v in lr.items())
        ck = torch.load(os.path.join(a.out, 'trainable.pt'), map_location='cpu', weights_only=False)
        assert all(torch.equal(v, lr[k]) for k, v in ck['state'].items()) and len(ck['state']) == len(lr) and ck['msg'] == 'wa' and ck['job'] == 'omsg'
        assert res['train']['steps_done'] == 0 and set(res['pre']) == {'answer', 'noa'} and set(res['controls']) == {'shufa', 'noa'}
        assert res['val']['answers']['mode'] == 'a' and res['controls']['noa']['answers']['n'] == 0 and res['controls']['shufa']['answers']['mode'] == 'shufa'
        assert res['hooks_fired'] == 0 and res['gates'] is None and res['channel']['sender_decode_steps'] == res['val']['answers']['decode_steps_mean']
        for f in ('preds_val.json', 'preds_fresh.json', 'preds_val_shufa.json', 'preds_val_noa.json'):
            assert len(json.load(open(os.path.join(a.out, f)))) == 2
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
        out = os.path.join(td, 'runs', 'OMSG-wa')
        T7.run([RUNNER, '--out', out, '--ptr-layer', '1'] + common, td)
        s = json.load(open(os.path.join(out, 'summary.json')))
        assert s['job'] == 'omsg' and s['msg'] == 'wa' and s['prereg'] == 'D8-98' and s['train']['steps_done'] == 2 and s['train_complete'] and s['complete']
        assert s['config']['msg'] == 'w' and s['config']['seed'] == 5 and s['val']['n'] == 2 and len(s['val']['em_agent']) == N
        assert set(s['controls']) == {'shufa', 'noa'} and set(s['pre']) == {'answer', 'noa'} and s['gates'] is None and s['hooks_fired'] == 0
        assert s['hooks'] == {'pre': {'answer': 0, 'noa': 0}, 'train': 0, 'val': 0, 'fresh': 0, 'shufa': 0, 'noa': 0}
        ch = s['channel']
        assert ch['medium'] == 'text window + text answer' and ch['state_bytes_fp16'] == 0 and ch['window'] == dict(source='ptr', k=4, layer=1, gate=ch['window']['gate'])
        assert 1.0 <= ch['sender_decode_steps'] <= 3.0 and ch['answer']['max_tokens'] == 3
        assert s['lr'] == {'lora': 1e-4, 'placeholder_and_gates': 1e-3} and all(k in s['scripts_sha'] for k in ('l8_msga.py', 'l8_msg.py', 'l8_ptr.py', 'l8_inj.py'))
        ck = torch.load(os.path.join(out, 'trainable.pt'), map_location='cpu', weights_only=False)
        assert ck['msg'] == 'wa' and all('.lrecv.' in k for k in ck['state'])
        for f in ('preds_val.json', 'preds_fresh.json', 'preds_val_shufa.json', 'preds_val_noa.json'):
            assert len(json.load(open(os.path.join(out, f)))) == 2
        # refusals: another arm, no pointer layer, an existing summary, a formal run without predictions
        for bad, word in ((['--msg', 'wi', '--out', os.path.join(td, 'X1'), '--ptr-layer', '1'], 'one arm'), (['--out', os.path.join(td, 'X2')], 'ptr-layer'),
                          (['--out', out, '--ptr-layer', '1'], 'never overwrite')):
            try:
                WA.main(bad + common)
                raise AssertionError(f'{bad[:2]} must be refused')
            except SystemExit as e:
                assert word in str(e), str(e)
        keep_build = L7.build_agent

        def no_model(*x, **k):                                                    # a broken guard must fail here, never reach a model download
            raise AssertionError('the refused call reached the model loading')

        L7.build_agent = no_model
        try:
            try:
                WA.main(['--out', os.path.join(td, 'X3'), '--ptr-layer', '1', '--b0-from', 'x', '--tsend-from', 'x', '--trecv-from', 'x', '--hf-cache', os.path.join(td, 'no-cache')]
                        + [c for c in common if c not in ('--tiny', '--keep-preds')])
                raise AssertionError('a formal run without --keep-preds must be refused')
            except SystemExit as e:
                assert 'keep-preds' in str(e)
            # 7 evaluation questions: the shufa control would be the identity
            p7 = os.path.join(td, 'val7.jsonl')
            r7 = T7.rows_for(7, N)
            for r in r7:
                r['id'] += 'w'
            D.write_jsonl(p7, r7)
            c7 = list(common)
            c7[c7.index('--val') + 1] = p7
            try:
                WA.main(['--out', os.path.join(td, 'X4'), '--ptr-layer', '1'] + c7)
                raise AssertionError('7 evaluation questions must be refused')
            except SystemExit as e:
                assert 'shufa' in str(e)
        finally:
            L7.build_agent = keep_build
