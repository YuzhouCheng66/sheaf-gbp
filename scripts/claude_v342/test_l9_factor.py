"""test_l9_factor.py (Claude, 2026-12-03): CPU tests of the LLM side of ladder L9 (D8-99): the split job, the comparator / control training and
the extraction of scores and decision states in the cache format of l9_heads.py, end to end on tiny models with N = 3 agents.
python -B -m pytest scripts/claude_v342/test_l9_factor.py -q -p no:cacheprovider"""
import json
import os
import random
import sys
import tempfile

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import l1_data as D  # noqa: E402
import l7_nagents as L7  # noqa: E402
import l9_factor as F9  # noqa: E402
import test_l7_nagents as T7  # noqa: E402

RUNNER = os.path.join(HERE, 'l9_factor.py')
L7RUNNER = os.path.join(HERE, 'l7_nagents.py')


def test_pure():
    assert F9.decidable(dict(union=['a', 'b'], gold='a')) and not F9.decidable(dict(union=['a'], gold='a')) and not F9.decidable(dict(union=['b', 'c'], gold='a'))
    assert F9.labels_of(['The Alpha', 'beta'], 'alpha') == [1.0, 0.0]


def test_cli_tiny():
    N = 3
    with tempfile.TemporaryDirectory() as td:
        rows = T7.rows_for(12, N)
        tr, va, fr, hd = rows[:6], rows[6:8], rows[8:10], rows[10:12]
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
        rc, gn, vr = (os.path.join(runs, f'{k}-N{N}-s5') for k in ('RECV', 'GEN', 'VER'))
        T7.run([L7RUNNER, '--job', 'recv', '--out', rc, '--steps', '2', '--batch', '2'] + c7, td)
        T7.run([L7RUNNER, '--job', 'gen', '--out', gn, '--recv-from', rc] + c7, td)
        # make sure some training rows are decidable whatever the tiny model answers: give every row a correct and a wrong candidate
        cj = json.load(open(os.path.join(gn, 'cands_train.json')))
        for r in cj['rows']:
            r['union'] = [r['gold'], 'zeta' if r['gold'] != 'zeta' else 'eta']
        json.dump(cj, open(os.path.join(gn, 'cands_train.json'), 'w'))
        T7.run([L7RUNNER, '--job', 'ver', '--out', vr, '--recv-from', rc, '--cands-from', os.path.join(gn, 'cands_train.json'), '--steps', '2', '--batch', '2'] + c7, td)
        c9 = ['--n-agents', str(N), '--seed', '5', '--tiny', '--allow-fallback-data', '--gen-batch', '2', '--score-batch', '4', '--warmup', '1', '--log-every', '1', '--max-ctx-tokens', '400', '--k-ev', '4',
              '--max-new-tokens', '3', '--sel-layer', '1', '--recv-from', rc, '--verify-from', vr]
        outs = {}
        for mode, role in (('pair', 'cmp'), ('unary', 'cmpu')):
            outs[mode] = os.path.join(runs, f'CMP-{mode}-N{N}-s5')
            T7.run([RUNNER, '--job', 'cmp', '--mode', mode, '--out', outs[mode], '--train', paths['train'], '--val', paths['val'], '--cands-from', gn, '--steps', '2', '--batch', '2', '--quick-n', '2'] + c9, td)
            s = json.load(open(os.path.join(outs[mode], 'summary.json')))
            assert s['job'] == 'cmp' and s['mode'] == mode and s['role'] == role and s['prereg'] == 'D8-99' and s['train']['steps_done'] == 2 and s['decidable_rows'] == 6
            assert s['train']['sequences'] == 2 * 2 * 2 and set(s['quick']['pair_acc']) == {'new', 'verify'}
            ck = torch.load(os.path.join(outs[mode], 'trainable.pt'), map_location='cpu', weights_only=False)
            assert ck['job'] == 'cmp' and ck['role'] == role and all(f'.{role}.' in k for k in ck['state'])
        ext = os.path.join(runs, f'EXT-N{N}-s5')
        T7.run([RUNNER, '--job', 'ext', '--out', ext, '--splits', f'val={paths["val"]},heads={paths["heads"]}', '--cmp-from', outs['pair'], '--cmpu-from', outs['unary']] + c9, td)
        s = json.load(open(os.path.join(ext, 'summary.json')))
        assert list(s['splits']) == ['val', 'heads'] and s['splits']['val']['families'] == ['u', 'u2', 'p'] and set(s['extra']) == {'cmp', 'cmpu'}
        for name in ('val', 'heads'):
            ix = json.load(open(os.path.join(ext, f'index_{name}.json')))
            fz = np.load(os.path.join(ext, f'feats_{name}.npz'))
            assert ix['n_agents'] == N and ix['split'] == name and ix['families'] == ['u', 'u2', 'p'] and len(ix['rows']) == 2
            U = sum(N * r['K'] for r in ix['rows']); Cn = sum(r['K'] for r in ix['rows']); Pn = sum(N * len(r['pairs']) for r in ix['rows'])
            assert fz['u_s'].shape == (U,) and fz['u_h'].shape == (U, ix['d']) and fz['u_h'].dtype == np.float16 and fz['u0_s'].shape == (Cn,)
            assert fz['u2_s'].shape == (U,) and fz['u2_h'].shape == (U, ix['d']) and fz['p_d'].shape == (Pn, 2) and fz['p_h'].shape == (Pn, 2, ix['d'])
            uo = co = po = 0
            for r in ix['rows']:
                assert r['u_off'] == uo and r['c_off'] == co and r['p_off'] == po and r['K'] == len(r['union']) == len(r['labels']) and len(r['tops']) == N
                assert r['pairs'] == [[x, y] for x in range(r['K']) for y in range(x + 1, r['K'])] and all(0 <= t < r['K'] for t in r['tops'])
                assert r['labels'] == [L7.em(c, r['gold']) for c in r['union']]
                uo += N * r['K']; co += r['K']; po += N * len(r['pairs'])
            assert np.isfinite(fz['u_s']).all() and np.isfinite(fz['u_h'].astype(np.float32)).all() and np.isfinite(fz['p_d']).all()
            # the summary's SUM readout is the argmax of the summed unary scores
            ok = [r['labels'][int(np.argmax(fz['u_s'][r['u_off']:r['u_off'] + N * r['K']].reshape(N, r['K']).sum(0)))] for r in ix['rows']]
            assert abs(s['splits'][name]['em_sum'] - 100.0 * float(np.mean(ok))) < 1e-6
        # the extraction without the optional evaluators writes only the unary family
        ext2 = os.path.join(runs, f'EXT0-N{N}-s5')
        T7.run([RUNNER, '--job', 'ext', '--out', ext2, '--splits', f'val={paths["val"]},heads={paths["heads"]}'] + c9, td)   # the same examples: the tiny vocabulary depends on them
        ix2 = json.load(open(os.path.join(ext2, 'index_val.json')))
        fz2 = np.load(os.path.join(ext2, 'feats_val.npz'))
        assert ix2['families'] == ['u'] and set(fz2.files) == {'u_s', 'u_h', 'u0_s'}
        fz = np.load(os.path.join(ext, 'feats_val.npz'))
        assert np.allclose(fz2['u_s'], fz['u_s'], atol=1e-4) and np.allclose(fz2['u_h'].astype(np.float32), fz['u_h'].astype(np.float32), atol=2e-2)
        # the split job: rows unseen by the excluded directories, resharded for N agents
        rng = random.Random(3)
        raw = [T7.raw_example(k, rng) for k in range(14)]
        rj = os.path.join(td, 'raw.json')
        json.dump(raw, open(rj, 'w'))
        ex_dir = os.path.join(td, 'ex')
        os.makedirs(ex_dir)
        D.write_jsonl(os.path.join(ex_dir, 'train.jsonl'), [dict(id='ex0'), dict(id='ex1'), dict(id='ex2')])
        so = os.path.join(td, 'splits_l9')
        T7.run([RUNNER, '--job', 'split', '--out', so, '--n-agents', '4', '--seed', '7', '--train-json', rj, '--exclude-dirs', ex_dir, '--n-rows', '5'], td)
        hr = D.read_jsonl(os.path.join(so, 'heads_N4.jsonl'))
        assert len(hr) == 5 and all(len(r['shards']) == 4 for r in hr) and not ({r['id'] for r in hr} & {'ex0', 'ex1', 'ex2'}) and len({r['id'] for r in hr}) == 5
        sm = json.load(open(os.path.join(so, 'summary.json')))
        assert sm['n_rows'] == 5 and sm['excluded_ids'] == 3 and sm['prereg'] == 'D8-99'
