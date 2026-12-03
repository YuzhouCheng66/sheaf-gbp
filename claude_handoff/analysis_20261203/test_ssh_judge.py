"""Tests of ssh_judge.py on synthetic runs (numpy only, no model). Written 2026-12-03 before any SSH evaluation."""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ssh_judge as J  # noqa: E402
import test_bsp_judge as TJ  # noqa: E402

N = TJ.N
oks = TJ.oks


def write_ssh(root, name, seed, val, fresh, job='ssh', em_shift=0.0, splits=('val', 'fresh')):
    d = os.path.join(root, name)
    os.makedirs(d)
    s = dict(job=job, complete=True, seed=seed, splits=list(splits), config=dict(gpu='fake', limit_eval=0), scripts_sha={'l8_ssh.py': 'e' * 64},
             head=dict(kind='lin', theta=0.4, sha256='f' * 64), dev_check=dict(exact_here=75.0, exact_fit=75.2, diff=-0.2, ok=True, tol=1.0),
             recv=dict(sha256='b' * 64), verify=dict(sha256='c' * 64), tsend=dict(sha256='d' * 64))
    for sp, share in (('val', val), ('fresh', fresh)):
        if sp not in splits:
            continue
        ok = oks(share)
        json.dump([dict(id=f'q{i}', type=('bridge' if i % 4 else 'comparison'), ok=dict(ver_sum=bool(v), select_p=not v)) for i, v in enumerate(ok)], open(os.path.join(d, f'preds_{sp}_ssh.json'), 'w'))
        s[sp] = dict(ssh=dict(em=100.0 * sum(ok) / len(ok) + em_shift, windows=dict(n=4 * N, exact_all=70.0), round1=dict(em_agent=[50.0, 52.0, 54.0, 56.0]), union=dict(any_correct=70.0),
                              em_variants=dict(select_p=55.0, vote=50.0), timing=dict(total_s_per_example=1.0)))
    json.dump(s, open(os.path.join(d, 'summary.json'), 'w'))
    return d


def case(root, seed, val, fresh, ssh_val, ssh_fresh, tsup=0.66, read=(63.0, 61.0), tag=''):
    run, ts, rd = TJ.scenario(root, seed, val, fresh, tsup=tsup, read=read, tag=tag)
    return run, write_ssh(root, f'SSH{tag}-s{seed}', seed, ssh_val, ssh_fresh), ts, rd


def judge(root, cases):
    out = os.path.join(root, f'judge{len(os.listdir(root))}.json')
    J.main(['--bsp'] + [c[0] for c in cases] + ['--ssh'] + [c[1] for c in cases] + ['--tsup'] + [c[2] for c in cases] + ['--read'] + [c[3] for c in cases] + ['--out', out])
    return json.load(open(out))


VAL = {'w64/a': 0.60, 's2t/g': 0.62, 's2t/a': 0.61, 's2t/o': 0.63}
FRESH = {'s2t/g': 0.59, 's2t/a': 0.585}


def test_best_arm():
    assert J.best_arm({'w64/a': 60.0, 's2t/g': 62.0, 's2t/a': 61.0}) == 's2t/g' and J.best_arm({'w64/a': 63.0, 's2t/g': 62.0, 's2t/a': 61.0}) == 'w64/a'
    assert J.best_arm({'w64/a': 60.0, 's2t/g': 60.0, 's2t/a': 59.0}) == 'w64/a' and J.best_arm({'w64/a': 59.0, 's2t/g': 60.0, 's2t/a': 60.0}) == 's2t/g'      # ties: the first of the order
    assert J.best_arm({'w64/a': 59.0, 's2t/g': 60.0, 's2t/a': 61.0, 's2t/o': 70.0}) == 's2t/a'                                                              # the oracle gate is not a real arm
    assert J.best_arm({'w64/a': 60.0, 's2t/g': 62.0}) is None and J.REAL == ('w64/a', 's2t/g', 's2t/a')


def test_adds_and_readouts(tmp_path):
    root = str(tmp_path)
    r = judge(root, [case(root, 342101, VAL, FRESH, 0.645, 0.60), case(root, 342202, VAL, FRESH, 0.64, 0.59)])
    a, b = r['seeds']
    assert a['best'] == 's2t/g' and a['labels']['primary'] == 'TRAINED-POINTER-ADDS-BELIEF-N4' and b['labels']['primary'] == 'TRAINED-POINTER-ADDS-BELIEF-N4'      # +2.5; exactly +2.0
    assert r['both']['primary'] == 'TRAINED-POINTER-ADDS-BELIEF-N4' and r['both']['beats_centralized'] is False
    assert a['paired_val']['ssh - s2t/g']['d'] == pytest.approx(2.5) and a['paired_val']['ssh - w64/a']['d'] == pytest.approx(4.5) and a['paired_val']['tsup - ssh']['d'] == pytest.approx(1.5)
    assert a['paired_val']['ssh - s2t/o']['d'] == pytest.approx(1.5) and (a['paired_val']['ssh - s2t/g']['won'], a['paired_val']['ssh - s2t/g']['lost']) == (5, 0)
    assert a['paired_fresh']['ssh - s2t/g']['d'] == pytest.approx(1.0) and 'by_type' not in a['paired_fresh']['ssh - s2t/g'] and set(a['paired_val']['ssh - s2t/g']['by_type']) == {'bridge', 'comparison'}
    assert a['closure']['gap'] == pytest.approx(6.0) and a['closure']['recovered'] == pytest.approx(4.5) and a['closure']['share'] == pytest.approx(0.75)
    assert a['em']['val']['ssh'] == pytest.approx(64.5) and a['em']['fresh']['ssh'] == pytest.approx(60.0) and a['em']['val']['tsup'] == pytest.approx(66.0)
    assert a['round1']['val']['em_agent_mean'] == pytest.approx(53.0) and a['windows']['val']['exact_all'] == 70.0 and a['run']['dev_check']['ok'] is True and a['run']['head']['kind'] == 'lin'
    # beats the centralized reader: VAL >= read + 1.0 and fresh >= read
    r = judge(root, [case(root, 342101, VAL, FRESH, 0.65, 0.62, tag='b'), case(root, 342202, VAL, FRESH, 0.64, 0.61, tag='b')])
    assert [o['labels']['beats_centralized'] for o in r['seeds']] == [True, True] and r['both']['beats_centralized'] is True
    r = judge(root, [case(root, 342101, VAL, FRESH, 0.65, 0.62, tag='c'), case(root, 342202, VAL, FRESH, 0.635, 0.62, tag='c')])       # 63.5 < 63.0 + 1.0
    assert [o['labels']['beats_centralized'] for o in r['seeds']] == [True, False] and r['both']['beats_centralized'] is False
    r = judge(root, [case(root, 342101, VAL, FRESH, 0.65, 0.605, tag='d'), case(root, 342202, VAL, FRESH, 0.65, 0.61, tag='d')])       # fresh 60.5 < 61.0
    assert [o['labels']['beats_centralized'] for o in r['seeds']] == [False, True]


def test_fresh_conditions_and_other_labels(tmp_path):
    root = str(tmp_path)
    # +2.5 on VAL but below s2t/g on fresh; +2.5 and above s2t/g on fresh but below the saved REF on fresh (58.20 / 58.30)
    r = judge(root, [case(root, 342101, VAL, FRESH, 0.645, 0.585), case(root, 342202, VAL, {'s2t/g': 0.57, 's2t/a': 0.57}, 0.645, 0.58)])
    assert [o['labels']['primary'] for o in r['seeds']] == ['TRAINED-POINTER-NEUTRAL-BELIEF-N4'] * 2 and r['both']['primary'] == 'TRAINED-POINTER-NEUTRAL-BELIEF-N4'
    r = judge(root, [case(root, 342101, VAL, {'s2t/g': 0.57, 's2t/a': 0.57}, 0.645, 0.585, tag='b'), case(root, 342202, VAL, {'s2t/g': 0.57, 's2t/a': 0.57}, 0.645, 0.585, tag='b')])
    assert [o['labels']['primary'] for o in r['seeds']] == ['TRAINED-POINTER-ADDS-BELIEF-N4'] * 2                    # 58.5 >= 58.20 and >= 58.30
    # the best arm is the anchor: +1.5 over it is not enough although +2.5 over s2t/g
    hi = dict(VAL, **{'w64/a': 0.63})
    r = judge(root, [case(root, 342101, hi, FRESH, 0.645, 0.60, tag='c'), case(root, 342202, VAL, FRESH, 0.58, 0.60, tag='c')])
    a, b = r['seeds']
    assert a['best'] == 'w64/a' and a['labels']['primary'] == 'TRAINED-POINTER-NEUTRAL-BELIEF-N4' and b['labels']['primary'] == 'TRAINED-POINTER-HURTS-BELIEF-N4'
    assert r['both']['primary'].startswith('no label holds on both seeds')
    # one arm missing: no primary label
    part = {k: v for k, v in VAL.items() if k != 's2t/a'}
    r = judge(root, [case(root, 342101, part, {'s2t/g': 0.59}, 0.645, 0.60, tag='d')])
    assert r['seeds'][0]['best'] is None and 'primary' not in r['seeds'][0]['labels'] and 'both' not in r
    # -1.99 is neutral, -2.0 hurts
    r = judge(root, [case(root, 342101, VAL, FRESH, 0.60, 0.60, tag='e'), case(root, 342202, VAL, FRESH, 0.605, 0.60, tag='e')])
    assert [o['labels']['primary'] for o in r['seeds']] == ['TRAINED-POINTER-HURTS-BELIEF-N4', 'TRAINED-POINTER-NEUTRAL-BELIEF-N4']


def test_refusals(tmp_path):
    root = str(tmp_path)
    c = case(root, 342101, VAL, FRESH, 0.645, 0.60)
    with pytest.raises(SystemExit):                                              # the records do not give the summary EM
        judge(root, [(c[0], write_ssh(root, 'SSHx', 342101, 0.645, 0.60, em_shift=0.5), c[2], c[3])])
    with pytest.raises(SystemExit):                                              # not an ssh run
        judge(root, [(c[0], write_ssh(root, 'SSHy', 342101, 0.645, 0.60, job='bsp'), c[2], c[3])])
    with pytest.raises(SystemExit):                                              # two ssh runs of one seed
        J.main(['--bsp', c[0], '--ssh', c[1], write_ssh(root, 'SSHz', 342101, 0.645, 0.60), '--tsup', c[2], '--read', c[3]])
    with pytest.raises(SystemExit):
        J.main(['--bogus'])
    bad = os.path.join(root, 'BADREAD')
    os.makedirs(bad)
    json.dump(dict(job='ceil_orw', seed=342101), open(os.path.join(bad, 'summary.json'), 'w'))
    with pytest.raises(SystemExit):                                              # a run of another kind given as the centralized reader
        J.main(['--bsp', c[0], '--ssh', c[1], '--tsup', c[2], '--read', bad])
    with pytest.raises(SystemExit):                                              # the reader run given as the oracle run
        J.main(['--bsp', c[0], '--ssh', c[1], '--tsup', c[3], '--read', c[3]])
