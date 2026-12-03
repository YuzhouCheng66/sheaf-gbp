"""Tests of bsp_judge.py on synthetic runs (numpy only, no model). Written 2026-12-03 before any formal BSP run."""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bsp_judge as J  # noqa: E402

N = 200


def oks(share, shift=0):
    """N questions, the first round(share * N) after a rotation by shift are right."""
    k = int(round(share * N))
    return [1.0 if (i - shift) % N < k else 0.0 for i in range(N)]


def write_bsp(root, name, seed, table, splits=('val', 'fresh')):
    """table: {split: {config: [ok per question]}}"""
    d = os.path.join(root, name)
    os.makedirs(d)
    s = dict(job='bsp', complete=True, seed=seed, configs=sorted({c for sp in splits for c in table[sp]}), splits=list(splits), gate_fit=dict(tau=-0.5, accuracy=0.9, n_slots=600),
             config=dict(gpu='fake', limit_eval=0, ptr_layer=16, sel_layer=18, k_ev=32, max_ctx_tokens=900), scripts_sha={'l8_bsp.py': 'a' * 64},
             recv=dict(sha256='b' * 64), verify=dict(sha256='c' * 64), tsend=dict(sha256='d' * 64))
    for sp in splits:
        s[sp] = {}
        for c in s['configs']:
            ok = table[sp][c]
            content, gate = c.split('/')
            json.dump([dict(id=f'q{i}', ok=dict(ver_sum=bool(v), select_p=not v, vote=False)) for i, v in enumerate(ok)], open(os.path.join(d, f'preds_{sp}_{content}_{gate}.json'), 'w'))
            s[sp][c] = dict(em=100.0 * sum(ok) / len(ok), windows=dict(n=4 * len(ok)), round1=dict(em_agent=[50.0] * 4), union=dict(any_correct=70.0),
                            em_variants=dict(select_p=55.0, vote=50.0), timing=dict(total_s_per_example=1.0))
    json.dump(s, open(os.path.join(d, 'summary.json'), 'w'))
    return d


def write_ref(root, name, seed, job, val_ok, fresh_em, val_em=None):
    d = os.path.join(root, name)
    os.makedirs(d)
    if job == 'ceil_orw':
        json.dump(dict(job=job, seed=seed), open(os.path.join(d, 'summary.json'), 'w'))
        json.dump([dict(id=f'q{i}', ok=dict(ver_sum=bool(v))) for i, v in enumerate(val_ok)], open(os.path.join(d, 'preds_val_orw_tsup.json'), 'w'))
    else:
        json.dump(dict(job=job, seed=seed, val=dict(all=dict(em=val_em)), fresh=dict(all=dict(em=fresh_em))), open(os.path.join(d, 'summary.json'), 'w'))
        json.dump([dict(id=f'q{i}', type=('bridge' if i % 4 else 'comparison')) for i in range(N)], open(os.path.join(d, 'preds_val_read_all.json'), 'w'))
    return d


def scenario(root, seed, val, fresh, tsup=0.66, read=(63.0, 61.0), tag=''):
    """val / fresh: {config: share right}; nested shares (shift 0) so that paired differences equal the differences of the shares."""
    table = dict(val={c: oks(v) for c, v in val.items()}, fresh={c: oks(v) for c, v in fresh.items()})
    for c in val:
        table['fresh'].setdefault(c, oks(0.5))
    run = write_bsp(root, f'BSP{tag}-s{seed}', seed, table)
    ts = write_ref(root, f'TSUP{tag}-s{seed}', seed, 'ceil_orw', oks(tsup), None)
    rd = write_ref(root, f'READ{tag}-s{seed}', seed, 'ceil_read', None, read[1], read[0])
    return run, ts, rd


def judge(root, runs, tsups, reads):
    out = os.path.join(root, f'judge{len(os.listdir(root))}.json')
    J.main(['--runs'] + runs + ['--tsup'] + tsups + ['--read'] + reads + ['--out', out])
    return json.load(open(out))


def test_three_and_gap_labels():
    assert J.three(2.0, 'X') == 'X-ADDS' and J.three(1.99, 'X') == 'X-NEUTRAL' and J.three(-2.0, 'X') == 'X-HURTS' and J.three(-1.99, 'X') == 'X-NEUTRAL'
    assert J.gap_label(3.0, 1.0, 2.0) == 'GAP-IS-GATE' and J.gap_label(1.0, 3.0, 2.0) == 'GAP-IS-FORMAT' and J.gap_label(1.0, 2.0, 3.0) == 'GAP-IS-SELECTION'
    assert J.gap_label(1.9, 1.0, 1.5) == 'GAP-MIXED'          # the largest is below +2.0
    assert J.gap_label(3.0, 3.0, 1.0) == 'GAP-MIXED'          # no single largest piece
    assert J.gap_label(2.0, -1.0, 0.0) == 'GAP-IS-GATE'


def test_paired_is_by_id_and_needs_the_same_questions():
    a = {f'q{i}': v for i, v in enumerate(oks(0.6))}
    b = {f'q{i}': v for i, v in reversed(list(enumerate(oks(0.5))))}       # another order of the same ids
    p = J.paired(a, b)
    assert abs(p['d'] - 10.0) < 1e-9 and p['won'] == 20 and p['lost'] == 0 and p['n'] == N and p['ci'][0] <= p['d'] <= p['ci'][1]
    b.pop('q0')
    with pytest.raises(SystemExit):
        J.paired(a, b)


def test_full_judgement(tmp_path):
    root = str(tmp_path)
    val = {'w64/a': 0.60, 'w64/o': 0.63, 's2t/o': 0.64, 's2t/a': 0.61, 's2t/n': 0.60, 's2t/g': 0.625}
    r1 = scenario(root, 342101, val, {'s2t/g': 0.60, 's2t/a': 0.58})
    r2 = scenario(root, 342202, dict(val, **{'w64/a': 0.605, 's2t/g': 0.63}), {'s2t/g': 0.59, 's2t/a': 0.58}, tsup=0.70)      # G 2.5, F 1.0, R 6.0
    res = judge(root, [r1[0], r2[0]], [r1[1], r2[1]], [r1[2], r2[2]])
    s1, s2 = res['seeds']
    assert s1['seed'] == 342101 and s2['seed'] == 342202
    assert abs(s1['em']['val']['w64/a'] - 60.0) < 1e-9 and abs(s1['em']['val']['tsup'] - 66.0) < 1e-9
    assert s1['anchor']['reproduced'] and s2['anchor']['reproduced']
    c = s1['paired_val']
    assert abs(c['s2t/g - w64/a']['d'] - 2.5) < 1e-9 and abs(c['G = w64/o - w64/a']['d'] - 3.0) < 1e-9 and abs(c['F = s2t/o - w64/o']['d'] - 1.0) < 1e-9 and abs(c['R = tsup - s2t/o']['d'] - 2.0) < 1e-9
    assert abs(c['G = w64/o - w64/a']['d'] + c['F = s2t/o - w64/o']['d'] + c['R = tsup - s2t/o']['d'] - c['tsup - w64/a']['d']) < 1e-9
    assert set(c['s2t/g - w64/a']['by_type']) == {'bridge', 'comparison'}
    assert s1['labels'] == dict(primary='SENTENCE-POINTER-ADDS-BELIEF-N4', beats_centralized=False, gate='CALIBRATED-GATE-NEUTRAL-BELIEF-N4', gap='GAP-IS-GATE')
    assert s2['labels']['primary'] == 'SENTENCE-POINTER-ADDS-BELIEF-N4' and s2['labels']['gate'] == 'CALIBRATED-GATE-ADDS-BELIEF-N4' and s2['labels']['gap'] == 'GAP-IS-SELECTION'
    assert res['both']['primary'] == 'SENTENCE-POINTER-ADDS-BELIEF-N4' and res['both']['beats_centralized'] is False
    assert res['both']['gate'].startswith('no label holds on both seeds') and res['both']['gap'] == 'GAP-MIXED'


def test_fresh_condition_and_centralized(tmp_path):
    root = str(tmp_path)
    val = {'w64/a': 0.60, 's2t/a': 0.60, 's2t/g': 0.65}
    a = scenario(root, 342101, val, {'s2t/g': 0.58, 's2t/a': 0.58}, tag='a')                       # fresh 58.0 < saved REF fresh 58.20
    b = scenario(root, 342101, val, {'s2t/g': 0.585, 's2t/a': 0.58}, tag='b')                      # fresh 58.5 >= 58.20
    c = scenario(root, 342101, val, {'s2t/g': 0.62, 's2t/a': 0.58}, read=(64.0, 62.0), tag='c')    # val 65.0 >= 64.0 + 1.0, fresh 62.0 >= 62.0
    d = scenario(root, 342101, val, {'s2t/g': 0.62, 's2t/a': 0.58}, read=(64.5, 62.0), tag='d')    # val 65.0 < 65.5
    e = scenario(root, 342101, val, {'s2t/g': 0.615, 's2t/a': 0.58}, read=(64.0, 62.0), tag='e')   # fresh 61.5 < 62.0
    f = scenario(root, 342101, dict(val, **{'s2t/g': 0.58}), {'s2t/g': 0.62, 's2t/a': 0.58}, tag='f')
    lab = [judge(root, [x[0]], [x[1]], [x[2]])['seeds'][0]['labels'] for x in (a, b, c, d, e, f)]
    assert lab[0]['primary'] == 'SENTENCE-POINTER-NEUTRAL-BELIEF-N4' and lab[1]['primary'] == 'SENTENCE-POINTER-ADDS-BELIEF-N4'
    assert [x['beats_centralized'] for x in lab[:5]] == [False, False, True, False, False]
    assert lab[0]['gate'] == 'CALIBRATED-GATE-ADDS-BELIEF-N4' and 'gap' not in lab[0]
    assert lab[5]['primary'] == 'SENTENCE-POINTER-HURTS-BELIEF-N4' and lab[5]['gate'] == 'CALIBRATED-GATE-HURTS-BELIEF-N4'
    assert 'both' not in judge(root, [a[0]], [a[1]], [a[2]])


def test_anchor_out_of_tolerance_and_pooling(tmp_path):
    root = str(tmp_path)
    t1 = dict(val={'w64/a': oks(0.61), 's2t/o': oks(0.64)}, fresh={})
    t2 = dict(val={'w64/o': oks(0.635), 's2t/n': oks(0.6)}, fresh={})                          # G 2.5, F 0.5, R 2.0
    t3 = dict(val={'s2t/g': oks(0.63)}, fresh={'s2t/g': oks(0.6)})
    d1 = write_bsp(root, 'A', 342101, t1, splits=('val',))
    d2 = write_bsp(root, 'B', 342101, t2, splits=('val',))
    d3 = write_bsp(root, 'C', 342101, t3)
    ts = write_ref(root, 'T', 342101, 'ceil_orw', oks(0.66), None)
    rd = write_ref(root, 'R', 342101, 'ceil_read', None, 61.0, 63.0)
    o = judge(root, [d1, d2, d3], [ts], [rd])['seeds'][0]
    assert not o['anchor']['reproduced'] and abs(o['anchor']['em'] - 61.0) < 1e-9                 # 61.0 against 60.10: outside 0.6
    assert o['labels']['primary'] == 'SENTENCE-POINTER-ADDS-BELIEF-N4' and o['labels']['gap'] == 'GAP-IS-GATE' and 'gate' not in o['labels']
    assert set(o['em']['val']) == {'w64/a', 's2t/o', 'w64/o', 's2t/n', 's2t/g', 'tsup'} and set(o['em']['fresh']) == {'s2t/g'}
    d4 = write_bsp(root, 'D', 342101, t3)
    with pytest.raises(SystemExit, match='given twice'):
        judge(root, [d1, d3, d4], [ts], [rd])


def test_refuses_bad_inputs(tmp_path):
    root = str(tmp_path)
    r = scenario(root, 342101, {'w64/a': 0.6, 's2t/g': 0.63}, {'s2t/g': 0.6})
    s = json.load(open(os.path.join(r[0], 'summary.json')))
    s['val']['s2t/g']['em'] += 0.5
    json.dump(s, open(os.path.join(r[0], 'summary.json'), 'w'))
    with pytest.raises(SystemExit, match='do not give the summary EM'):
        judge(root, [r[0]], [r[1]], [r[2]])
    s['val']['s2t/g']['em'] -= 0.5
    s['complete'] = False
    json.dump(s, open(os.path.join(r[0], 'summary.json'), 'w'))
    with pytest.raises(SystemExit, match='not a complete bsp run'):
        judge(root, [r[0]], [r[1]], [r[2]])
    q = scenario(root, 342101, {'w64/a': 0.6, 's2t/g': 0.63}, {'s2t/g': 0.6}, tag='q')
    wrong = write_ref(root, 'TX', 342101, 'ceil_read', None, 61.0, 63.0)
    with pytest.raises(SystemExit, match='not the ceil_orw run'):
        judge(root, [q[0]], [wrong], [q[2]])
    short = write_ref(root, 'TS', 342101, 'ceil_orw', oks(0.66)[:N - 1], None)
    with pytest.raises(SystemExit, match='same questions'):
        judge(root, [q[0]], [short], [q[2]])


def test_anchor_per_seed_and_centralized_needs_both_seeds(tmp_path):
    root = str(tmp_path)
    a = scenario(root, 342101, {'w64/a': 0.60, 's2t/g': 0.65}, {'s2t/g': 0.62}, read=(64.0, 62.0))      # beats the centralized reader
    b = scenario(root, 342202, {'w64/a': 0.61, 's2t/g': 0.65}, {'s2t/g': 0.62}, read=(64.5, 62.0))      # does not; anchor 61.0 against 60.50
    res = judge(root, [a[0], b[0]], [a[1], b[1]], [a[2], b[2]])
    assert [o['labels']['beats_centralized'] for o in res['seeds']] == [True, False] and res['both']['beats_centralized'] is False
    assert res['seeds'][1]['anchor']['reproduced'] and res['seeds'][1]['anchor']['saved'] == 60.50
    c = scenario(root, 342202, {'w64/a': 0.595, 's2t/g': 0.65}, {'s2t/g': 0.62}, tag='c')               # 59.5: within 0.6 of 60.10 but not of 60.50
    assert not judge(root, [c[0]], [c[1]], [c[2]])['seeds'][0]['anchor']['reproduced']
