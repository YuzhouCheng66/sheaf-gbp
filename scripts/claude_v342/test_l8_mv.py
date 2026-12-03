"""test_l8_mv.py (Claude, 2026-12-03): CPU tests of MV (D8-98 appendix 20), the belief pipeline with a multi-view candidate union.
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -B -m pytest scripts/claude_v342/test_l8_mv.py -q -p no:cacheprovider"""
import json
import os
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
import l8_mv as MV  # noqa: E402
import test_l7_nagents as T7  # noqa: E402

L7RUNNER = os.path.join(HERE, 'l7_nagents.py')


def test_parse_views():
    assert MV.parse_views('') == [] and MV.parse_views(None) == []
    v = MV.parse_views('b0=runs/a/preds_{split}.json:cands, own=C:/x/p_{split}.json:own_cands')
    assert v == [('b0', 'runs/a/preds_{split}.json', 'cands'), ('own', 'C:/x/p_{split}.json', 'own_cands')]
    for bad in ('b0', 'b0=path', 'b0=path:picks', 'base=p:cands', 'a=p:cands,a=q:cands', '=p:cands'):
        with pytest.raises(SystemExit):
            MV.parse_views(bad)


def test_extended_registers_only_round1_lists():
    orig_union, orig_round1 = L7.union, L7.round1_answers
    cands = {'q1': [['Paris'], ['paris'], ['Rome']], 'q2': [['x'], ['x'], ['x']]}

    def fake_round1(C, examples, *a, **k):
        return {}, cands, {}, {}

    L7.round1_answers = fake_round1
    try:
        extras = {'q1': [('v', 'Rome.'), ('v', 'Berlin'), ('w', 'the Berlin'), ('w', 'Oslo')], 'q2': [('w', 'the'), ('w', '')]}
        assert L7.norm('the') == ''
        with MV.Extended(extras) as ext:
            got = L7.round1_answers(None, [dict(id='q1'), dict(id='q2')])
            assert got[1] is cands
            assert L7.union(cands['q1']) == ['Paris', 'Rome', 'Berlin', 'Oslo']                 # normalised duplicates are not added twice
            assert L7.union(cands['q2']) == ['x']                                               # an extra that normalises to nothing is never a candidate
            assert L7.union([['Paris'], ['paris'], ['Rome']]) == ['Paris', 'Rome']             # an equal list that was not registered
            assert ext.base_n == {'q1': 2, 'q2': 1}
        assert L7.union is orig_union and L7.round1_answers is fake_round1
        with pytest.raises(ZeroDivisionError):
            with MV.Extended(extras):
                1 / 0
        assert L7.union is orig_union and L7.round1_answers is fake_round1
    finally:
        L7.round1_answers = orig_round1
    assert L7.union(cands['q1']) == ['Paris', 'Rome']


class FakeExt:
    def __init__(self, base_n, fused):
        self.base_n, self.fused = base_n, fused


def rec(qid, gold, union, scores, pick):
    return dict(id=qid, gold=gold, union=union, ver_scores=[[round(x, 4) for x in row] for row in scores], picks=dict(ver_sum=union[pick]))


def test_annotate_uses_the_unrounded_sums():
    # the reviewer's reproducer: bfloat16-grid scores whose exact sums tie (0.09375 / 0.09375; the judge takes the first) while the sums
    # of the 4-decimal records do not (0.0936 / 0.0938)
    sc = [[0.03125, 0.09375], [0.03125, 0.0], [0.03125, 0.0], [0.0, 0.0]]
    fused = [sum(r[c] for r in sc) for c in range(2)]
    assert fused[0] == fused[1] and L7.argmax_first(fused) == 0
    rounded = np.asarray([[round(x, 4) for x in r] for r in sc]).sum(0)
    assert int(np.argmax(rounded)) == 1                                       # the rounded records would pick the other candidate
    r1 = rec('q1', 'paris', ['Paris', 'Rome'], sc, 0)
    # q2: base union = [right, wrong]; an extra wrong candidate has the largest sum -> MV wrong, base right
    sc2 = [[1.0, 0.0, 2.0], [1.0, 0.0, 2.0], [0.0, 0.5, 1.0], [0.0, 0.0, 0.0]]
    r2 = rec('q2', 'oslo', ['Oslo', 'Bergen', 'Lima'], sc2, 2)
    # q3: the base union has no correct answer, the extra one is correct and wins (a rescued question)
    sc3 = [[0.5, 3.0], [0.5, 3.0], [0.0, 0.0], [0.0, 0.0]]
    r3 = rec('q3', 'kyoto', ['Nara', 'Kyoto'], sc3, 1)
    ext = FakeExt(dict(q1=2, q2=2, q3=1), dict(q1=fused, q2=[2.0, 0.5, 5.0], q3=[1.0, 6.0]))
    extras = dict(q1=[], q2=[('va', 'Lima'), ('vb', 'lima')], q3=[('va', 'Kyoto')])
    m = MV.annotate([r1, r2, r3], ext, extras, 4, 64, 32)
    assert r1['pick_base'] == 'Paris' and r1['ok_base'] == 1.0
    assert r2['pick_base'] == 'Oslo' and r2['ok_base'] == 1.0 and r2['src'] == [['base'], ['base'], ['va', 'vb']]
    assert r3['pick_base'] == 'Nara' and r3['ok_base'] == 0.0 and r3['src'] == [['base'], ['va']]
    assert abs(m['ver_sum'] - 200.0 / 3) < 1e-9 and abs(m['ver_sum_base'] - 200.0 / 3) < 1e-9
    assert m['base_right_mv_wrong'] == 1 and m['mv_right_base_wrong'] == 1 and abs(m['pick_changed'] - 200.0 / 3) < 1e-9
    assert abs(m['base_any'] - 200.0 / 3) < 1e-9 and m['ext_any'] == 100.0
    assert m['rescuable'] == dict(n=1, picked_correct=100.0) and m['pick_extra']['n'] == 2 and m['pick_extra']['em'] == 50.0
    assert m['per_view'] == dict(va=dict(new_candidates=2, new_correct=1, picked=2, picked_correct=1), vb=dict(new_candidates=1, new_correct=0, picked=1, picked_correct=0))
    assert abs(m['cond_select'] - 200.0 / 3) < 1e-9 and abs(m['cond_select_base'] - 100.0) < 1e-9
    assert m['auroc']['extra'] is not None and m['auroc']['base'] is not None
    assert m['extra_candidate_bytes'] == (4 + 5) / 3 and m['extra_strings_wire_bytes'] == 3 * (4 + 5) / 3 and m['window_bytes_uncounted'] == 4 * 32 * 2 * 3
    assert m['wire_bytes_extra'] == m['extra_strings_wire_bytes'] + m['window_bytes_uncounted']
    # sums that do not belong to the recorded scores are refused; so is a pick that is not the arg max of the kept sums
    with pytest.raises(RuntimeError):
        MV.annotate([rec('q1', 'paris', ['Paris', 'Rome'], sc, 0)], FakeExt(dict(q1=2), dict(q1=[0.5, 0.09375])), dict(q1=[]), 4, 64, 32)
    with pytest.raises(RuntimeError):
        MV.annotate([rec('q1', 'paris', ['Paris', 'Rome'], sc, 1)], FakeExt(dict(q1=2), dict(q1=fused)), dict(q1=[]), 4, 64, 32)


def test_load_extras_refuses_other_shapes():
    with tempfile.TemporaryDirectory() as td:
        ok = [dict(id='a', cands=[['x', 'a second beam answer'], [''], ['y z']]), dict(id='b', cands=[['x'], ['x'], ['w']])]   # only the first answer of an agent is read
        json.dump(ok, open(os.path.join(td, 'ok_val.json'), 'w'))
        ex, files = MV.load_extras([('v', os.path.join(td, 'ok_{split}.json'), 'cands')], 'val', ['a', 'b'], 3)
        assert ex == dict(a=[('v', 'x'), ('v', 'y z')], b=[('v', 'x'), ('v', 'x'), ('v', 'w')]) and files['v']['n'] == 2
        with pytest.raises(SystemExit):                                       # a file of another N
            MV.load_extras([('v', os.path.join(td, 'ok_{split}.json'), 'cands')], 'val', ['a', 'b'], 4)
        json.dump([dict(id='a', cands=['x', 'y', 'z'])], open(os.path.join(td, 'flat_val.json'), 'w'))
        with pytest.raises(SystemExit):                                       # strings instead of lists
            MV.load_extras([('v', os.path.join(td, 'flat_{split}.json'), 'cands')], 'val', ['a'], 3)
        with pytest.raises(SystemExit):
            MV.load_extras([('v', os.path.join(td, 'ok_{split}.json'), 'own_cands')], 'val', ['a'], 3)


def test_cli_tiny(monkeypatch):
    N = 3
    orig_union, orig_round1, orig_judge = L7.union, L7.round1_answers, L7.judge
    made = []
    real_prompter = MV.BP.PtrPrompter

    def spy(*a, **k):
        made.append((a[1:], dict(k)))
        return real_prompter(*a, **k)

    monkeypatch.setattr(MV.BP, 'PtrPrompter', spy)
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
        bp = os.path.join(runs, f'BPTR-N{N}-s5')
        frm = ['--tsend-from', ts, '--recv-from', rc, '--verify-from', vr, '--ptr-layer', '0', '--hf-cache', os.path.join(td, 'no-cache')]
        T7.run([os.path.join(HERE, 'l8_bptr.py'), '--out', bp, '--configs', 'ptr/8,ptrn/4'] + common + frm, td)
        sb = json.load(open(os.path.join(bp, 'summary.json')))
        ref = os.path.join(bp, 'preds_{split}_ptr_k8.json')
        mv_args = common + frm + ['--k-win', '8', '--ref', ref]

        # (a) no views: MV is B-PTR, record by record
        o0 = os.path.join(runs, 'MV0')
        assert MV.main(['--out', o0] + mv_args) == 0
        assert L7.union is orig_union and L7.round1_answers is orig_round1 and L7.judge is orig_judge
        assert made == [((N, 400, 4, 1, 0, 8), dict(use_none=False))]            # (N, context, k_ev, selector layer, POINTER layer, window), never the gated pointer
        s0 = json.load(open(os.path.join(o0, 'summary.json')))
        assert s0['job'] == 'mv' and s0['prereg'] == 'D8-98' and s0['complete'] and s0['views'] == []
        for sp, n in (('val', 4), ('fresh', 3)):
            a = json.load(open(os.path.join(o0, f'preds_{sp}_mv_k8.json')))
            b = json.load(open(ref.replace('{split}', sp)))
            assert len(a) == len(b) == n
            raw = json.load(open(os.path.join(o0, f'preds_{sp}_mv_k8.raw.json')))
            assert [r['id'] for r in raw['records']] == [r['id'] for r in a] and set(raw['fused']) == set(raw['base_n']) == {r['id'] for r in a}
            for x in a:
                assert np.allclose(raw['fused'][x['id']], np.asarray(x['ver_scores'], dtype=float).sum(0), atol=1e-3)
            for x, y in zip(a, b):
                assert x['id'] == y['id'] and x['union'] == y['union'] and x['cands'] == y['cands'] and x['picks'] == y['picks'] and x['ver_scores'] == y['ver_scores']
                assert x['n_base'] == len(x['union']) and x['src'] == [['base']] * len(x['union']) and x['pick_base'] == x['picks']['ver_sum']
            m = s0[sp]['mv/k8']
            assert m['em_variants'] == sb[sp]['ptr/k8']['em_variants'] and m['doc_ctx'] == sb[sp]['ptr/k8']['doc_ctx']
            assert m['mv']['ver_sum'] == m['mv']['ver_sum_base'] == m['em_variants']['ver_sum'] and m['mv']['pick_extra']['n'] == 0 and m['mv']['per_view'] == {}
            assert m['mv']['ref']['n'] == n and m['mv']['ref']['same_base_union'] == n and m['mv']['ref']['same_base_pick'] == n and m['mv']['ref']['max_abs_score_diff_on_equal_unions'] == 0.0
            assert m['mv']['wire_bytes_extra'] == N * (8 - 4) * 2 * (N - 1)

        # (b) three views: a fabricated one (a unique wrong string, the gold answer, an empty answer), the run's own candidates again, the no-evidence answers
        gold = {r['id']: r['answer'] for r in va + fr}
        for sp, rs in (('val', va), ('fresh', fr)):
            fab = [dict(id=r['id'], cands=[[f'fab {r["id"]} zz'], [r['answer']], ['']]) for r in rs]
            json.dump(fab, open(os.path.join(td, f'fab_{sp}.json'), 'w', encoding='utf-8'))
        views = f'fab={td}/fab_{{split}}.json:cands,dup={ref}:cands,own={ref}:own_cands'
        o1 = os.path.join(runs, 'MV1')
        assert MV.main(['--out', o1, '--views', views] + mv_args) == 0
        assert L7.union is orig_union and L7.round1_answers is orig_round1 and L7.judge is orig_judge
        s1 = json.load(open(os.path.join(o1, 'summary.json')))
        assert [v['name'] for v in s1['views']] == ['fab', 'dup', 'own'] and set(s1['view_files']['val']) == {'fab', 'dup', 'own'} and len(s1['view_files']['val']['fab']['sha256']) == 64
        for sp, n in (('val', 4), ('fresh', 3)):
            a = json.load(open(os.path.join(o1, f'preds_{sp}_mv_k8.json')))
            b = {r['id']: r for r in json.load(open(ref.replace('{split}', sp)))}
            ok, okb, n_extra_pick, fab_new, own_new = [], [], 0, 0, 0
            for x in a:
                y = b[x['id']]
                nb = x['n_base']
                U = x['union']
                assert U[:nb] == y['union'] and x['cands'] == y['cands']
                keys = [L7.norm(c) for c in U]
                assert len(set(keys)) == len(keys) and all(keys[nb:])                                    # no duplicate, no empty extra candidate
                assert L7.norm(f'fab {x["id"]} zz') in keys and L7.norm(gold[x['id']]) in keys
                for o in y['own_cands']:
                    assert not L7.norm(o[0]) or L7.norm(o[0]) in keys
                assert x['src'][:nb] == [['base']] * nb and x['src'][keys.index(L7.norm(f'fab {x["id"]} zz'))] == ['fab']
                assert all(s and 'dup' not in s for s in x['src'][nb:])                                  # the run's own candidates add nothing
                S = np.asarray(x['ver_scores'], dtype=float)
                assert S.shape == (N, len(U))
                assert np.allclose(S[:, :nb], np.asarray(y['ver_scores'], dtype=float), atol=2e-3)       # same prompts, other batch composition
                tot = S.sum(0)
                pk, pkb = int(np.argmax(tot)), int(np.argmax(tot[:nb]))
                assert x['picks']['ver_sum'] == U[pk] and x['pick_base'] == U[pkb]
                ok.append(L7.em(U[pk], gold[x['id']])); okb.append(L7.em(U[pkb], gold[x['id']]))
                assert x['ok']['ver_sum'] == ok[-1] and x['ok_base'] == okb[-1]
                n_extra_pick += int(pk >= nb)
                fab_new += sum('fab' in s for s in x['src'][nb:]); own_new += sum('own' in s for s in x['src'][nb:])
            m = s1[sp]['mv/k8']['mv']
            assert abs(m['ver_sum'] - 100.0 * np.mean(ok)) < 1e-9 and abs(m['ver_sum_base'] - 100.0 * np.mean(okb)) < 1e-9
            assert m['ext_any'] == 100.0 and m['base_any'] == sb[sp]['ptr/k8']['union']['any_correct'] and m['ext_size'] >= m['base_size'] + 1.0
            assert m['pick_extra']['n'] == n_extra_pick and m['per_view']['fab']['new_candidates'] == fab_new >= n and m['per_view'].get('own', dict(new_candidates=0))['new_candidates'] == own_new
            assert 'dup' not in m['per_view'] or m['per_view']['dup']['new_candidates'] == 0
            assert m['rescuable']['n'] == sum(1 for x in a if not any(L7.em(c, gold[x['id']]) for c in x['union'][:x['n_base']]))
            assert m['ref']['same_base_union'] == n and m['ref']['max_abs_score_diff_on_equal_unions'] < 2e-3
            assert s1[sp]['mv/k8']['union']['any_correct'] == 100.0 and s1[sp]['mv/k8']['em_variants']['ver_sum'] == m['ver_sum']

        # (c) refusals
        with pytest.raises(SystemExit):
            MV.main(['--out', o1, '--views', views] + mv_args)                                           # never overwrite
        no_keep = [x for x in mv_args if x != '--keep-preds']
        with pytest.raises(SystemExit):
            MV.main(['--out', os.path.join(runs, 'MV2')] + no_keep)
        json.dump(json.load(open(os.path.join(td, 'fab_val.json')))[:-1], open(os.path.join(td, 'short_val.json'), 'w'))
        json.dump(json.load(open(os.path.join(td, 'fab_fresh.json'))), open(os.path.join(td, 'short_fresh.json'), 'w'))
        with pytest.raises(SystemExit):
            MV.main(['--out', os.path.join(runs, 'MV3'), '--views', f'fab={td}/short_{{split}}.json:cands'] + mv_args)
        assert not os.path.exists(os.path.join(runs, 'MV3', 'summary.json'))
        n_made = len(made)
        with pytest.raises(SystemExit):                                                                  # a --ref that cannot be read stops before the model is built
            MV.main(['--out', os.path.join(runs, 'MV4')] + [x if x != ref else os.path.join(td, 'nothing_{split}.json') for x in mv_args])
        assert len(made) == n_made and not os.path.exists(os.path.join(runs, 'MV4', 'summary.json'))
        assert L7.union is orig_union and L7.round1_answers is orig_round1 and L7.judge is orig_judge
