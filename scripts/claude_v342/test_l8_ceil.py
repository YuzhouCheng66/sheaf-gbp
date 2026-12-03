"""test_l8_ceil.py (Claude, 2026-12-03): CPU tests of CEIL (D8-98 appendix 24), the evidence-ceiling diagnostics.
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -B -m pytest scripts/claude_v342/test_l8_ceil.py -q -p no:cacheprovider"""
import json
import os
import random
import sys
import tempfile

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import pytest  # noqa: E402
import torch  # noqa: E402
import l1_data as D  # noqa: E402
import l1_model as M  # noqa: E402
import l7_nagents as L7  # noqa: E402
import l8_ceil as CE  # noqa: E402
import test_l7_nagents as T7  # noqa: E402

L7RUNNER = os.path.join(HERE, 'l7_nagents.py')


def test_conditions():
    for N in (2, 4):
        for r in T7.rows_for(5, N):
            titles = [p[0] for p in r['all_paragraphs']]
            g = CE.gold_info(r)
            assert [x['index'] for x in g] == sorted(titles.index(t) for t in r['gold_title']) and {x['title'] for x in g} == set(r['gold_title'])
            for x in g:
                k = r['gold_title'].index(x['title'])
                assert x['shard'] == r['gold_shards'][k] and x['sup'] == r['sup'][x['shard']] and x['sup']
                assert x['title'] in [p[0] for p in r['shards'][x['shard']]]
            assert CE.read_paragraphs(r, 'all') == r['all_paragraphs']
            g2 = CE.read_paragraphs(r, 'gold2')
            assert [p[0] for p in g2] == [x['title'] for x in g] and all(p == r['all_paragraphs'][titles.index(p[0])] for p in g2)
            g4 = CE.read_paragraphs(r, 'gold2d2')
            idx = [titles.index(p[0]) for p in g4]
            dis = [i for i in range(10) if titles[i] not in r['gold_title']]
            assert len(g4) == 4 and idx == sorted(idx) and set(idx) == {x['index'] for x in g} | set(dis[:2])
            su = CE.read_paragraphs(r, 'sup')
            assert su == [[x['title'], x['sup']] for x in g] and all(set(s) < set(r['all_paragraphs'][titles.index(t)][1]) for t, s in su)
            a1 = CE.read_paragraphs(r, 'ans1')
            own = [x for x in g if x['shard'] == r['answer_owner']]
            assert len(a1) == 1 and a1[0] == r['all_paragraphs'][own[0]['index']] and r['answer'] in ' '.join(a1[0][1])
            assert CE.read_paragraphs(dict(r, answer_owner=None), 'ans1') is None and CE.read_paragraphs(dict(r, answer_owner='none'), 'ans1') is None
            assert r['all_paragraphs'] == [[t, s] for t, s in r['all_paragraphs']]           # nothing was modified in place
            with pytest.raises(ValueError):
                CE.read_paragraphs(r, 'gold3')
    # a splits_l1 row (two shards, no gold_shards): gold_title[k] / sup[k] belong to shard k
    row = D.shard_example(T7.raw_example(0, random.Random(3)), random.Random(4))
    g = CE.gold_info(row)
    assert {x['shard'] for x in g} == {0, 1} and all(x['sup'] == row['sup'][x['shard']] and x['title'] == row['gold_title'][x['shard']] for x in g)
    assert len(CE.read_paragraphs(row, 'gold2')) == 2
    with pytest.raises(ValueError):
        CE.oracle_text(row, 0, 'tsup')                                                       # oracle windows are defined on N-agent rows only
    r = T7.rows_for(1, 4)[0]
    with pytest.raises(ValueError):
        CE.gold_info(dict(r, gold_title=[r['gold_title'][0]] * 2))
    with pytest.raises(ValueError):
        CE.gold_info(dict(r, gold_shards=[r['gold_shards'][1], r['gold_shards'][0]]))        # a gold paragraph that is not in the shard named for it
    with pytest.raises(ValueError):
        CE.read_paragraphs(dict(r, answer_owner=[i for i in range(4) if i not in r['gold_shards']][0]), 'ans1')


def test_conditions_against_the_raw_example():
    # gold paragraphs at random context positions, the answer in either of them: every document set is derived from the raw example alone
    rng = random.Random(11)
    words = list(T7.WORDS)
    for k in range(60):
        rng.shuffle(words)
        ctx = [[f'{w} title', [f'{w} is a fact .', f'more about {w} .', f'the end of {w} .']] for w in words[:10]]
        ga, gb = sorted(rng.sample(range(10), 2))
        hold = rng.choice([ga, gb])
        ans = f'zebra{k}'
        ctx[hold][1][1] = f'the answer here is {ans} .'
        sf = [[ctx[ga][0], rng.randrange(3)], [ctx[gb][0], 1], [ctx[gb][0], 2]]
        raw = dict(_id=f'r{k}', question='what ?', answer=ans, type='bridge', level='easy', supporting_facts=sf, context=ctx)
        N = rng.choice([2, 3, 4, 5])
        two = D.shard_example(raw, rng)                                                  # a splits_l1 row: the coin flip may list the gold paragraphs in reverse
        assert CE.read_paragraphs(two, 'gold2') == [ctx[ga], ctx[gb]] and CE.read_paragraphs(two, 'ans1') == [ctx[hold]]
        row = T7.L7D.reshard_row(two, N, rng)
        want_sup = {ctx[ga][0]: [ctx[ga][1][sf[0][1]]], ctx[gb][0]: [ctx[gb][1][1], ctx[gb][1][2]]}
        assert CE.read_paragraphs(row, 'gold2') == [ctx[ga], ctx[gb]]
        dis = [i for i in range(10) if i not in (ga, gb)][:2]
        assert CE.read_paragraphs(row, 'gold2d2') == [ctx[i] for i in sorted([ga, gb] + dis)]
        assert CE.read_paragraphs(row, 'sup') == [[ctx[ga][0], want_sup[ctx[ga][0]]], [ctx[gb][0], want_sup[ctx[gb][0]]]]
        assert CE.read_paragraphs(row, 'ans1') == [ctx[hold]]
        assert CE.read_paragraphs(row, 'all') == ctx
        for i in range(N):
            mine = [j for j in (ga, gb) if ctx[j][0] in [p[0] for p in row['shards'][i]]]
            if not mine:
                assert CE.oracle_text(row, i, 'tsup') == '' and CE.oracle_text(row, i, 'gold') == ''
            else:
                j = mine[0]
                assert len(mine) == 1 and CE.oracle_text(row, i, 'tsup') == f" Title: {ctx[j][0]}\n{' '.join(want_sup[ctx[j][0]])}"
                assert CE.oracle_text(row, i, 'gold') == f" Title: {ctx[j][0]}\n{' '.join(ctx[j][1])}"


class FakeAgent:
    bos = None

    def ids(self, text):
        return [ord(c) for c in text]


def test_oracle_windows():
    N = 4
    rows = T7.rows_for(3, N)
    for r in rows:
        titles = [p[0] for p in r['all_paragraphs']]
        for i in range(N):
            ts, gd = CE.oracle_text(r, i, 'tsup'), CE.oracle_text(r, i, 'gold')
            if i not in r['gold_shards']:
                assert ts == '' and gd == ''
                continue
            t = r['gold_title'][r['gold_shards'].index(i)]
            assert ts == f" Title: {t}\n{' '.join(r['sup'][i])}"
            assert gd == f" Title: {t}\n{' '.join(r['all_paragraphs'][titles.index(t)][1])}" and len(gd) > len(ts)
        with pytest.raises(ValueError):
            CE.oracle_text(r, r['gold_shards'][0], 'para')
    with pytest.raises(ValueError):
        CE.OraclePrompter(FakeAgent(), N, 400, 4, 1, 'ptr')
    P = CE.OraclePrompter(FakeAgent(), N, 400, 4, 1, 'tsup')
    W = P.all_windows(rows, 'val')
    assert len(W) == N and all(len(w) == len(rows) for w in W)
    for i in range(N):
        for b, r in enumerate(rows):
            assert W[i][b] == [ord(c) for c in CE.oracle_text(r, i, 'tsup')]
    assert P.n_win == N * len(rows) and P.n_empty == (N - 2) * len(rows) and P.n_tok == sum(len(w) for ws in W for w in ws)
    again = P.all_windows(rows, 'val')
    assert again == W and P.n_win == N * len(rows)                                           # cached by (tag, agent, question id): nothing is counted twice
    P.all_windows(rows[:1], 'fresh')
    assert P.n_win == N * len(rows) + N


def tiny_pair(rows, seed=5):
    tiny = M.tiny_models(rows + [L7.TINY_WORDS], seed)
    return M.build_pair('B4', 'hetero', torch.device('cpu'), model=M.TINY_NAMES[0], tiny=tiny, grad_ckpt=False, max_ctx=400, lora_r=4, lora_alpha=8, lora_dropout=0.0)


def fake_b4(pair, path, seed=5, arm='B4', drop=None, nested=True):
    g = torch.Generator().manual_seed(7)
    st = {n: torch.randn(p.shape, generator=g) * 0.05 for n, p in pair.named_parameters() if 'lora_' in n}
    if drop:
        st.pop(sorted(st)[0])
    torch.save(dict(arm=arm, pair='hetero', seed=seed, models=[M.TINY_NAMES[0]], state=({M.TINY_NAMES[0]: st} if nested else st)), path)
    return st


def test_load_reader():
    rows = T7.rows_for(4, 3)
    with tempfile.TemporaryDirectory() as td:
        pair = tiny_pair(rows)
        p = os.path.join(td, 'trainable.pt')
        for nested in (True, False):
            st = fake_b4(pair, p, nested=nested)
            info = CE.load_reader(pair, p, M.TINY_NAMES[0], 5)
            own = dict(pair.named_parameters())
            assert info['n_tensors'] == len(st) > 0 and len(info['sha256']) == 64 and info['arm'] == 'B4'
            assert CE.load_reader(pair, p, M.TINY_NAMES[0], 5, expect=dict(lora_r=4, lora_alpha=8))['n_tensors'] == len(st)      # keys the checkpoint does not record are not compared
            assert all(torch.allclose(own[n].float(), t.float()) for n, t in st.items())
        for kw in (dict(seed=6), dict(arm='B0'), dict(drop=True)):
            fake_b4(pair, p, **kw)
            with pytest.raises(SystemExit):
                CE.load_reader(pair, p, M.TINY_NAMES[0], 5)
        fake_b4(pair, p)
        with pytest.raises(SystemExit):
            CE.load_reader(pair, p, 'another-model', 5)
        ck = torch.load(p, weights_only=False)
        ck['config'] = dict(lora_r=4, lora_alpha=8)
        torch.save(ck, p)
        assert CE.load_reader(pair, p, M.TINY_NAMES[0], 5, expect=dict(lora_r=4, lora_alpha=8))['n_tensors'] > 0
        with pytest.raises(SystemExit):
            CE.load_reader(pair, p, M.TINY_NAMES[0], 5, expect=dict(lora_r=4, lora_alpha=32))                                       # a B4 checkpoint that holds another model's state


def write_splits(td, N, n_val=5, n_fresh=3, n_train=0):
    rows = T7.rows_for(n_train + n_val + n_fresh, N)
    tr, va, fr = rows[:n_train], rows[n_train:n_train + n_val], rows[n_train + n_val:]
    for tag, rs in (('v', va), ('f', fr)):
        for r in rs:
            r['id'] += tag
    va[1]['answer_owner'] = None                                                             # one question without an answer owner
    paths = {}
    for name, rs in (('train', tr), ('val', va), ('fresh', fr)):
        paths[name] = os.path.join(td, f'{name}.jsonl')
        D.write_jsonl(paths[name], rs)
    return paths, tr, va, fr


def test_cli_tiny_read(monkeypatch):
    N = 4
    seen = []
    real = CE.M.eval_plain

    def spy(pair, rows, *a, **k):
        seen.append((pair.max_ctx, [[p[0] for p in r['all_paragraphs']] for r in rows], [[list(p[1]) for p in r['all_paragraphs']] for r in rows], [r['id'] for r in rows]))
        return real(pair, rows, *a, **k)

    monkeypatch.setattr(CE.M, 'eval_plain', spy)
    with tempfile.TemporaryDirectory() as td:
        paths, _tr, va, fr = write_splits(td, N)
        common = ['--seed', '5', '--val', paths['val'], '--fresh', paths['fresh'], '--tiny', '--allow-fallback-data', '--eval-batch', '2', '--max-new-tokens', '3', '--lora-r', '4', '--lora-alpha', '8',
                  '--read-ctx-tokens', '400', '--hf-cache', os.path.join(td, 'no-cache')]
        rd = os.path.join(td, 'B4q')
        os.makedirs(rd)
        fake_b4(tiny_pair(va + fr), os.path.join(rd, 'trainable.pt'))
        out = os.path.join(td, 'READ')
        assert CE.main(['--job', 'read', '--out', out, '--reader-from', rd] + common) == 0
        s = json.load(open(os.path.join(out, 'summary.json')))
        assert s['job'] == 'ceil_read' and s['prereg'] == 'D8-98' and s['complete'] and s['conds'] == list(CE.READ_CONDS) and s['reader']['n_tensors'] > 0 and s['splits'] == ['val', 'fresh']
        assert 'l8_ceil.py' in s['scripts_sha'] and s['config']['read_ctx_tokens'] == 400
        assert s['data']['val']['sha256'] == M.file_sha256(paths['val']) and s['data']['fresh']['n'] == len(fr)
        part = json.load(open(os.path.join(out, 'partial.json')))
        assert part['partial'] and set(part['results']['fresh']) == set(CE.READ_CONDS) and part['results']['val']['gold2']['em'] == s['val']['gold2']['em']
        assert len(seen) == 10 and all(x[0] == 400 for x in seen)
        k = 0
        for sp, rs in (('val', va), ('fresh', fr)):
            for cond in CE.READ_CONDS:
                _ctx, titles, sents, ids = seen[k]
                k += 1
                want = [(r, CE.read_paragraphs(r, cond)) for r in rs]
                want = [(r, p) for r, p in want if p is not None]
                assert ids == [r['id'] for r, _p in want] and titles == [[q[0] for q in p] for _r, p in want] and sents == [[q[1] for q in p] for _r, p in want]
                m = s[sp][cond]
                n_out = 1 if (sp == 'val' and cond == 'ans1') else 0
                assert m['n_questions'] == len(rs) - n_out and m['n_left_out'] == n_out and m['n'] == len(rs) - n_out
                assert m['paragraphs_mean'] == dict(all=10, gold2=2, gold2d2=4, sup=2, ans1=1)[cond] and m['empty_paragraphs'] == 0 and m['prompt_tokens_mean'] > 0
                recs = json.load(open(os.path.join(out, f'preds_{sp}_read_{cond}.json')))
                assert [r['id'] for r in recs] == ids and abs(m['em'] - 100.0 * sum(r['em'] for r in recs) / len(recs)) < 1e-9
                assert all(r['prompt_tokens'] > 0 for r in recs) and abs(m['prompt_tokens_mean'] - sum(r['prompt_tokens'] for r in recs) / len(recs)) < 1e-9
                base = {r['id']: r['em'] for r in json.load(open(os.path.join(out, f'preds_{sp}_read_all.json')))}
                same = 100.0 * sum(base[i] for i in ids) / len(ids)
                assert abs(m['em_all_same_questions'] - same) < 1e-9 and abs(m['d_vs_all'] - (m['em'] - same)) < 1e-9
            assert s[sp]['all']['d_vs_all'] == 0.0
        # refusals: an existing summary, a condition list that does not start with the reference, a formal run without a checkpoint
        with pytest.raises(SystemExit):
            CE.main(['--job', 'read', '--out', out, '--reader-from', rd] + common)
        with pytest.raises(SystemExit):
            CE.main(['--job', 'read', '--out', os.path.join(td, 'R2'), '--reader-from', rd, '--conds', 'gold2,all'] + common)
        with pytest.raises(SystemExit):
            CE.main(['--job', 'read', '--out', os.path.join(td, 'R3'), '--reader-from', rd, '--splits', 'val,test'] + common)
        assert CE.main(['--job', 'read', '--out', os.path.join(td, 'R4'), '--conds', 'all,sup', '--splits', 'val'] + common) == 0      # --tiny may run without a checkpoint
        s4 = json.load(open(os.path.join(td, 'R4', 'summary.json')))
        assert s4['reader'] is None and s4['splits'] == ['val'] and 'fresh' not in s4 and set(s4['val']) == {'all', 'sup'}


def test_cli_tiny_orw(monkeypatch):
    N = 3
    made = []
    real = CE.OraclePrompter

    class Spy(real):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            made.append(self)
            self.sent = []

        def windows(self, batch, i, tag=''):
            out = super().windows(batch, i, tag)
            self.sent.append((tag, i, [ex['id'] for ex in batch], [list(w) for w in out]))
            return out

    monkeypatch.setattr(CE, 'OraclePrompter', Spy)
    with tempfile.TemporaryDirectory() as td:
        paths, _tr, va, fr = write_splits(td, N, n_train=6)
        common = ['--n-agents', str(N), '--seed', '5', '--val', paths['val'], '--fresh', paths['fresh'], '--tiny', '--keep-preds', '--allow-fallback-data', '--eval-batch', '2', '--gen-batch', '2',
                  '--score-batch', '4', '--max-ctx-tokens', '400', '--k-ev', '4', '--max-new-tokens', '3', '--sel-layer', '1']
        c7 = common + ['--train', paths['train'], '--warmup', '1', '--log-every', '1', '--budget', '8']
        runs = os.path.join(td, 'runs')
        rc, gn, vr = (os.path.join(runs, f'{k}-N{N}-s5') for k in ('RECV', 'GEN', 'VER'))
        T7.run([L7RUNNER, '--job', 'recv', '--out', rc, '--steps', '2', '--batch', '2'] + c7, td)
        T7.run([L7RUNNER, '--job', 'gen', '--out', gn, '--recv-from', rc] + c7, td)
        T7.run([L7RUNNER, '--job', 'ver', '--out', vr, '--recv-from', rc, '--cands-from', os.path.join(gn, 'cands_train.json'), '--steps', '2', '--batch', '2'] + c7, td)
        out = os.path.join(td, 'ORW')
        assert CE.main(['--job', 'orw', '--out', out, '--recv-from', rc, '--verify-from', vr, '--hf-cache', os.path.join(td, 'no-cache')] + common) == 0
        s = json.load(open(os.path.join(out, 'summary.json')))
        assert s['job'] == 'ceil_orw' and s['complete'] and s['kinds'] == list(CE.ORW_KINDS) and s['recv']['role'] == 'recv' and s['verify']['role'] == 'verify'
        assert [p.kind for p in made] == ['tsup', 'gold'] and all((p.N, p.max_ctx, p.k_ev, p.sel_layer) == (N, 400, 4, 1) for p in made)
        by = {r['id']: r for r in va + fr}
        for P in made:
            assert {t.split('/')[0] for t, _i, _ids, _w in P.sent} == {'val', 'fresh'}
            for _tag, i, ids, ws in P.sent:
                for qid, w in zip(ids, ws):
                    assert w == [int(t) for t in P.ag.ids(CE.oracle_text(by[qid], i, P.kind))]
                    assert bool(w) == (i in by[qid]['gold_shards'])
        for sp, rs in (('val', va), ('fresh', fr)):
            for kind in CE.ORW_KINDS:
                m = s[sp][f'orw/{kind}']
                recs = json.load(open(os.path.join(out, f'preds_{sp}_orw_{kind}.json')))
                assert [r['id'] for r in recs] == [r['id'] for r in rs] and all(len(r['cands']) == N and len(r['ver_scores']) == N for r in recs)
                assert abs(m['em'] - 100.0 * sum(r['ok']['ver_sum'] for r in recs) / len(recs)) < 1e-9 and m['em'] == m['em_variants']['ver_sum']
                assert m['windows']['n'] == N * len(rs) and abs(m['windows']['empty_rate'] - (N - 2) / N) < 1e-9 and m['windows']['tokens_mean_nonempty'] > 0
            assert s[sp]['orw/gold']['windows']['tokens_mean_nonempty'] > s[sp]['orw/tsup']['windows']['tokens_mean_nonempty']
        with pytest.raises(SystemExit):                                                       # splits_l1-style rows (no gold_shards) are refused before the model is loaded
            two = os.path.join(td, 'two.jsonl')
            D.write_jsonl(two, [D.shard_example(T7.raw_example(k, random.Random(k)), random.Random(k)) for k in range(3)])
            CE.main(['--job', 'orw', '--out', os.path.join(td, 'O2'), '--recv-from', rc, '--verify-from', vr, '--n-agents', '2', '--seed', '5', '--val', two, '--fresh', two, '--tiny', '--allow-fallback-data'])
