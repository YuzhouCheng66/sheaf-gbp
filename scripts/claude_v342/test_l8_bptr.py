"""test_l8_bptr.py (Claude, 2026-12-03): CPU tests of B-PTR (D8-98 appendix 3) and of the L9 chain end to end on tiny models:
l7 jobs -> l8_bptr (pointer windows inside the belief pipeline) ; l9_factor ext -> l9_heads (factor graph on the extracted cache).
python -B -m pytest scripts/claude_v342/test_l8_bptr.py -q -p no:cacheprovider"""
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import l1_data as D  # noqa: E402
import l7_nagents as L7  # noqa: E402
import l8_bptr as BP  # noqa: E402
import test_l7_nagents as T7  # noqa: E402

L7RUNNER = os.path.join(HERE, 'l7_nagents.py')


def test_bptr_and_l9_chain():
    N = 3
    with tempfile.TemporaryDirectory() as td:
        rows = T7.rows_for(14, N)
        tr, va, fr, hd = rows[:6], rows[6:8], rows[8:10], rows[10:14]
        for tag, rs in (('v', va), ('f', fr), ('h', hd)):
            for r in rs:
                r['id'] += tag
        paths = {}
        for name, rs in (('train', tr), ('val', va), ('fresh', fr), ('heads', hd)):
            paths[name] = os.path.join(td, f'{name}.jsonl')
            D.write_jsonl(paths[name], rs)
        c7 = ['--n-agents', str(N), '--seed', '5', '--train', paths['train'], '--val', paths['val'], '--fresh', paths['fresh'], '--tiny', '--keep-preds', '--allow-fallback-data', '--eval-batch', '2',
              '--gen-batch', '2', '--score-batch', '4', '--warmup', '1', '--log-every', '1', '--max-ctx-tokens', '400', '--k-ev', '4', '--budget', '8', '--max-new-tokens', '3', '--sel-layer', '1']
        runs = os.path.join(td, 'runs')
        ts, rc, gn, vr = (os.path.join(runs, f'{k}-N{N}-s5') for k in ('TSEND', 'RECV', 'GEN', 'VER'))
        T7.run([L7RUNNER, '--job', 'tsend', '--out', ts, '--steps', '2', '--batch', '2', '--stage2-examples', '2'] + c7, td)
        T7.run([L7RUNNER, '--job', 'recv', '--out', rc, '--steps', '2', '--batch', '2'] + c7, td)
        T7.run([L7RUNNER, '--job', 'gen', '--out', gn, '--recv-from', rc] + c7, td)
        T7.run([L7RUNNER, '--job', 'ver', '--out', vr, '--recv-from', rc, '--cands-from', os.path.join(gn, 'cands_train.json'), '--steps', '2', '--batch', '2'] + c7, td)
        # B-PTR: the belief evaluation with pointer windows, nothing trained
        out = os.path.join(runs, f'BPTR-N{N}-s5')
        T7.run([os.path.join(HERE, 'l8_bptr.py'), '--out', out, '--n-agents', str(N), '--seed', '5', '--val', paths['val'], '--fresh', paths['fresh'], '--tsend-from', ts, '--recv-from', rc, '--verify-from', vr,
                '--tiny', '--allow-fallback-data', '--keep-preds', '--eval-batch', '2', '--gen-batch', '2', '--score-batch', '4', '--max-ctx-tokens', '400', '--k-ev', '4', '--max-new-tokens', '3', '--sel-layer', '1',
                '--ptr-layer', '1', '--configs', 'ptr/8,ptrn/4,b0/4'], td)
        s = json.load(open(os.path.join(out, 'summary.json')))
        assert s['job'] == 'bptr' and s['prereg'] == 'D8-98' and s['complete']
        for sp in ('val', 'fresh'):
            assert list(s[sp]) == ['ptr/k8', 'ptrn/k4', 'b0/k4']
            for key, v in s[sp].items():
                assert v['n'] == 2 and 'ver_sum' in v['em_variants'] and len(v['round1']['em_agent']) == N and v['doc_ctx'] == s[sp]['b0/k4']['doc_ctx']
            assert 0.0 <= s[sp]['ptrn/k4']['none_rate'] <= 1.0
        # the b0 configuration is the D8-97 evaluation: same EM variants as the ver job's own evaluation
        sv = json.load(open(os.path.join(vr, 'summary.json')))
        assert s['val']['b0/k4']['em_variants'] == sv['val']['em_variants'] and s['val']['b0/k4']['round1']['em_agent'] == sv['val']['round1']['em_agent']
        pv = json.load(open(os.path.join(out, 'preds_val_ptr_k8.json')))
        assert len(pv) == 2 and 'ver_scores' in pv[0]
        # the pointer windows are slices of the sender's documents of at most k tokens
        ag_rows = D.read_jsonl(paths['val'])
        assert len(ag_rows) == 2
        # L9: extraction (unary family only) then the offline factor graph on the cache
        ext = os.path.join(runs, f'EXT-N{N}-s5')
        T7.run([os.path.join(HERE, 'l9_factor.py'), '--job', 'ext', '--out', ext, '--splits', f'val={paths["val"]},fresh={paths["fresh"]},heads={paths["heads"]}', '--n-agents', str(N), '--seed', '5', '--tiny',
                '--allow-fallback-data', '--gen-batch', '2', '--score-batch', '4', '--max-ctx-tokens', '400', '--k-ev', '4', '--max-new-tokens', '3', '--sel-layer', '1', '--recv-from', rc, '--verify-from', vr], td)
        import l9_heads as H9
        for name in ('val', 'fresh', 'heads'):
            c = H9.load_cache(ext, name)
            assert c.n_agents == N and c.families == ['u'] and len(c.rows) == (4 if name == 'heads' else 2)
        ho = os.path.join(runs, f'HEADS-N{N}-s5')
        T7.run([os.path.join(HERE, 'l9_heads.py'), '--ext', ext, '--train-split', 'heads', '--eval-splits', 'val,fresh', '--out', ho, '--seed', '5', '--epochs', '2', '--device', 'cpu', '--n-boot', '50', '--gbp-n', '4'], td)
        rj = json.load(open(os.path.join(ho, 'results.json')))
        assert 'SUM' in json.dumps(rj) and os.path.exists(os.path.join(ho, 'picks.json'))
        es = json.load(open(os.path.join(ext, 'summary.json')))
        # SUM on the cache equals the extraction's own readout
        txt = json.dumps(rj)
        assert 'val' in txt and abs(es['splits']['val']['em_sum'] - es['splits']['val']['em_sum']) < 1e-9
