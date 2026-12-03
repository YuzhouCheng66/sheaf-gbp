"""tests of pf_judge.py on synthetic records"""
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import pytest  # noqa: E402
import pf_judge as J  # noqa: E402

N = 200


def oks(n_ok, shift=0):
    """N verdicts with n_ok ones; shift rotates which questions are right"""
    v = [1.0] * n_ok + [0.0] * (N - n_ok)
    return v[-shift:] + v[:-shift] if shift else v


def make(td, name, seed, job, arms, second=None, gpu='G', tau=-0.5, flip=()):
    """arms: {split: {config: [N verdicts]}}; second: {config: set of question indices where the sweep opened a slot}"""
    d = os.path.join(td, name)
    os.makedirs(d)
    cfgs = list(next(iter(arms.values())))
    s = dict(job=job, complete=True, seed=seed, configs=cfgs, splits=list(arms), config=dict(gpu=gpu, limit_eval=0, ptr_layer=16, sel_layer=18, k_ev=32, max_ctx_tokens=900),
             scripts_sha={'l8_pf.py': 'a' * 64, 'l8_bsp.py': 'b' * 64}, recv=dict(sha256='r' * 64), verify=dict(sha256='v' * 64), tsend=dict(sha256='t' * 64), gate_fit=dict(tau=tau, accuracy=0.9, n_slots=600),
             timings=dict(peak_gpu_gb=20.0, total_s=100.0))
    for sp, cs in arms.items():
        s[sp] = {}
        for c, v in cs.items():
            content, gate = c.split('/')
            recs = []
            for q, ok in enumerate(v):
                sec = bool(second and q in second.get(c, ()))
                sent = [dict(silent=False, silent1=(q in flip), text=f'w{q}', second=False), dict(silent=not sec, silent1=True, text=(f'{c}{q}' if sec else f'x{q}'), second=sec)]
                recs.append(dict(id=f'q{q}', ok=dict(ver_sum=ok), type=('bridge' if q % 4 else 'comparison'), sent=sent))
            json.dump(recs, open(os.path.join(d, f'preds_{sp}_{content}_{gate}.json'), 'w'))
            s[sp][c] = dict(em=100.0 * sum(v) / len(v), windows=dict(n=2 * N), round1=dict(em_agent=[50.0, 52.0]), union=dict(any_correct=66.0), em_variants=dict(select_p=59.0, vote=54.0),
                            timing=dict(total_s_per_example=0.9))
    json.dump(s, open(os.path.join(d, 'summary.json'), 'w'))
    return d


def ceil(td, name, seed, job, val, fresh=None):
    d = os.path.join(td, name)
    os.makedirs(d)
    if job == 'ceil_read':
        json.dump(dict(job=job, seed=seed, val=dict(all=dict(em=val)), fresh=dict(all=dict(em=fresh))), open(os.path.join(d, 'summary.json'), 'w'))
    else:
        json.dump(dict(job=job, seed=seed), open(os.path.join(d, 'summary.json'), 'w'))
        json.dump([dict(id=f'q{q}', ok=dict(ver_sum=ok)) for q, ok in enumerate(val)], open(os.path.join(d, 'preds_val_orw_tsup.json'), 'w'))
    return d


def test_three_and_boot():
    assert J.three(2.0, 'X') == 'X-ADDS-N4' and J.three(1.99, 'X') == 'X-NEUTRAL-N4' and J.three(-2.0, 'X') == 'X-HURTS-N4' and J.three(-1.99, 'X', '-S2-N4') == 'X-NEUTRAL-S2-N4'
    lo, hi = J.boot([1.0] * 50 + [0.0] * 50)
    assert 38.0 < lo < 44.0 and 56.0 < hi < 62.0 and J.boot([0.0] * 10) == (0.0, 0.0)
    assert J.take(['--runs', 'a', 'b', '--out', 'c'], '--runs') == (['a', 'b'], ['--out', 'c']) and J.take(['--out', 'c'], '--runs') == ([], ['--out', 'c'])


def test_judge():
    with tempfile.TemporaryDirectory() as td:
        # seed 1: par/gp = s2/g + exactly 2.0 (4 of 200), every gain on a question the sweep changed; fresh above the saved REF
        base = oks(120)                                                          # 60.0
        pgp = list(base)
        for q in (120, 121, 122, 123):
            pgp[q] = 1.0                                                         # 62.0
        pg = list(base)
        pg[120] = 1.0                                                            # 60.5
        sgp = list(base)
        sgp[0] = 0.0                                                             # 59.5
        po = oks(128)
        changed = {'par/gp': {120, 121, 122, 123, 5}, 's2/gp': {0, 7}}
        a1 = make(td, 'A1', 342101, 'pf', dict(val={'par/gp': pgp}, fresh={'par/gp': oks(117)}), second=changed)     # fresh 58.5 >= 58.20
        b1 = make(td, 'B1', 342101, 'pf', dict(val={'s2/g': base, 'par/g': pg}))
        c1 = make(td, 'C1', 342101, 'pf', dict(val={'s2/gp': sgp, 'par/o': po}), second=changed)
        # seed 2: the same VAL verdicts, but fresh below the saved REF (58.30) -> the primary label falls back to NEUTRAL
        a2 = make(td, 'A2', 342202, 'pf', dict(val={'par/gp': pgp}, fresh={'par/gp': oks(116)}), second=changed)     # fresh 58.0
        b2 = make(td, 'B2', 342202, 'pf', dict(val={'s2/g': base, 'par/g': pg}))
        bsp1 = make(td, 'S1', 342101, 'bsp', dict(val={'s2t/g': base, 'w64/a': oks(120, 3), 's2t/o': oks(125)}))
        bsp2 = make(td, 'S2', 342202, 'bsp', dict(val={'s2t/g': oks(122, 1)}))                                       # 61.0: 1.0 away -> not reproduced
        rd1, rd2 = ceil(td, 'R1', 342101, 'ceil_read', 61.0, 58.5), ceil(td, 'R2', 342202, 'ceil_read', 61.5, 58.0)
        t1 = ceil(td, 'T1', 342101, 'ceil_orw', oks(132))
        out = os.path.join(td, 'o.json')
        res, both = J.main(['--runs', a1, b1, c1, a2, b2, '--bsp', bsp1, bsp2, '--tsup', t1, '--read', rd1, rd2, '--out', out])
        r1, r2 = res[342101], res[342202]
        assert abs(r1['em']['val']['par/gp'] - 62.0) < 1e-9 and abs(r1['em']['val']['s2/g'] - 60.0) < 1e-9 and abs(r1['em']['val']['tsup'] - 66.0) < 1e-9
        p = r1['paired_val']['par/gp - s2/g']
        assert abs(p['d'] - 2.0) < 1e-9 and (p['won'], p['lost'], p['n']) == (4, 0, N) and p['ci'][0] > 0
        assert r1['labels'] == dict(primary='PAIR-FACTOR-POINTER-ADDS-BELIEF-N4', positive=True, beats_centralized=True, content='PARAGRAPH-CONTENT-NEUTRAL-N4',
                                    pair_s2='PAIR-FACTOR-NEUTRAL-S2-N4', pair_par='PAIR-FACTOR-NEUTRAL-PAR-N4')
        assert abs(r1['paired_val']['par/gp - par/g']['d'] - 1.5) < 1e-9 and abs(r1['paired_val']['s2/gp - s2/g']['d'] + 0.5) < 1e-9
        ch = r1['paired_val']['par/gp - par/g | changed']
        assert ch['n'] == 5 and abs(ch['d'] - 60.0) < 1e-9 and (ch['won'], ch['lost']) == (3, 0)
        un = r1['paired_val']['par/gp - par/g | unchanged']
        assert un['n'] == N - 5 and un['differ'] == 0 and un['same_slots'] == 100.0
        ch = r1['paired_val']['s2/gp - s2/g | changed']
        assert ch['n'] == 2 and abs(ch['d'] + 50.0) < 1e-9
        a = r1['anchor']
        assert a['reproduced'] and a['bsp_from'] == 'run' and a['bsp'] == 60.0 and a['same_slots'] == 100.0 and a['same_verdict'] == 100.0 and a['slots'] == 2 * N
        assert abs(r1['paired_val']['par/gp - w64/a']['d'] - 2.0) < 1e-9 and abs(r1['paired_val']['tsup - par/gp']['d'] - 4.0) < 1e-9 and abs(r1['paired_val']['par/o - s2t/o']['d'] - 1.5) < 1e-9
        assert set(r1['paired_val']['par/gp - s2/g']['by_type']) == {'bridge', 'comparison'}
        g = r1['gate']
        assert g['taus'] == [-0.5] and g['one_tau'] and g['slots'] == 2 * N and g['same_first_pass'] == 100.0 and g['gpus'] == ['G'] and set(g['configs']) == {'par/gp', 's2/g', 'par/g', 's2/gp'}
        # seed 2: fresh 58.0 < 58.30 -> NEUTRAL although VAL is +2.0; the interval is still above 0; not above the centralized reader on VAL (62.0 < 62.5)
        assert r2['labels']['primary'] == 'PAIR-FACTOR-POINTER-NEUTRAL-BELIEF-N4' and r2['labels']['positive'] is True and r2['labels']['beats_centralized'] is False
        assert not r2['anchor']['reproduced'] and r2['anchor']['same_verdict'] < 100.0 and 'pair_s2' not in r2['labels']
        assert both['primary'].startswith('NO LABEL') and both['positive'] is True and both['beats_centralized'] is False and both['content'] == 'PARAGRAPH-CONTENT-NEUTRAL-N4' and both['pair_s2'] is None
        assert json.load(open(out))['both'] == both
        # one seed alone gives no two-seed label; without the BSP run the saved EM is the anchor
        res, both = J.main(['--runs', a1, b1])
        assert all(v is None for v in both.values()) and res[342101]['anchor']['bsp_from'] == 'saved' and res[342101]['anchor']['bsp'] == 60.00 and res[342101]['anchor']['reproduced']
        assert 'beats_centralized' not in res[342101]['labels']
        # runs of one seed whose gate differs: two values of tau, and 3 of the 400 slots decided differently before the sweep
        b9 = make(td, 'B9', 342101, 'pf', dict(val={'s2/g': base, 'par/g': pg}), tau=-0.4, flip=(1, 2, 3), gpu='H')
        res, _b = J.main(['--runs', a1, b9])
        g = res[342101]['gate']
        assert g['taus'] == [-0.5, -0.4] and not g['one_tau'] and abs(g['same_first_pass'] - 100.0 * (2 * N - 3) / (2 * N)) < 1e-9 and g['gpus'] == ['G', 'H']
        # a HURTS primary; an interval that includes 0 is not positive
        hurt = list(base)
        for q in range(4):
            hurt[q] = 0.0
        a3 = make(td, 'A3', 342101, 'pf', dict(val={'par/gp': hurt}, fresh={'par/gp': oks(117)}))
        res, _b = J.main(['--runs', a3, b1])
        assert res[342101]['labels']['primary'] == 'PAIR-FACTOR-POINTER-HURTS-BELIEF-N4' and res[342101]['labels']['positive'] is False
        mixed = list(base)
        mixed[0], mixed[120] = 0.0, 1.0
        a4 = make(td, 'A4', 342101, 'pf', dict(val={'par/gp': mixed}, fresh={'par/gp': oks(117)}))
        res, _b = J.main(['--runs', a4, b1])
        assert res[342101]['labels']['primary'] == 'PAIR-FACTOR-POINTER-NEUTRAL-BELIEF-N4' and res[342101]['labels']['positive'] is False
        # refusals: a configuration twice, records that do not give the summary EM, a run of another job, another seed's oracle run
        with pytest.raises(SystemExit):
            J.main(['--runs', a1, a3])
        s = json.load(open(os.path.join(b2, 'summary.json')))
        s['val']['s2/g']['em'] += 0.5
        json.dump(s, open(os.path.join(b2, 'summary.json'), 'w'))
        with pytest.raises(SystemExit):
            J.main(['--runs', a2, b2])
        with pytest.raises(SystemExit):
            J.main(['--runs', bsp1])
        with pytest.raises(SystemExit):
            J.main(['--runs'])
        t_bad = ceil(td, 'T9', 342101, 'ceil_read', 60.0, 60.0)
        with pytest.raises(SystemExit):
            J.main(['--runs', a1, b1, '--tsup', t_bad])
