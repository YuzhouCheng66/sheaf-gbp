"""tests of pa_judge.py on synthetic records"""
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import pytest  # noqa: E402
import pa_judge as PJ  # noqa: E402

N = 200
OLD = ('o' * 64, 'p' * 64)                                                       # the D8-97 reader and verifier


def oks(n_ok, extra=(), drop=()):
    v = [1.0] * n_ok + [0.0] * (N - n_ok)
    for q in extra:
        v[q] = 1.0
    for q in drop:
        v[q] = 0.0
    return v


def ev(td, name, seed, arms, reader, gpu='G', limit=0, lp_shift=None, text_tag='w', tsend='t' * 64):
    """an l8_pf-format run. arms: {split: {config: [N verdicts]}}; every question has 2 sender slots; a gate ending in g / k2 / o / n silences slot 1"""
    d = os.path.join(td, name)
    os.makedirs(d)
    cfgs = list(next(iter(arms.values())))
    s = dict(job='pf', complete=True, seed=seed, configs=cfgs, splits=list(arms), config=dict(gpu=gpu, limit_eval=limit, ptr_layer=16, sel_layer=18, k_ev=32, max_ctx_tokens=900),
             scripts_sha={'l8_pf.py': 'a' * 64, 'l8_pa.py': 'c' * 64}, recv=dict(sha256=reader[0]), verify=dict(sha256=reader[1]), tsend=dict(sha256=tsend), gate_fit=None, timings=dict(peak_gpu_gb=20.0, total_s=100.0))
    for sp, cs in arms.items():
        s[sp] = {}
        for c, v in cs.items():
            content, gate = c.split('/')
            recs = []
            for q, ok in enumerate(v):
                lp1 = -0.25 + (lp_shift if (lp_shift and q == 7) else 0.0)
                sent = [dict(silent=(gate == 'n'), silent1=(gate == 'n'), text=f'{text_tag}{q}', none_logp=-3.0, second=False, n_tok=(0 if gate == 'n' else 5)),
                        dict(silent=(gate != 'a'), silent1=(gate != 'a'), text=f'x{q}', none_logp=lp1, second=False, n_tok=(7 if gate == 'a' else 0))]
                recs.append(dict(id=f'q{q}', ok=dict(ver_sum=ok), type=('bridge' if q % 4 else 'comparison'), sent=sent))
            json.dump(recs, open(os.path.join(d, f'preds_{sp}_{content}_{gate}.json'), 'w'))
            s[sp][c] = dict(em=100.0 * sum(v) / len(v), windows=dict(n=2 * N), round1=dict(em_agent=[50.0, 52.0], either_correct=60.0), union=dict(any_correct=66.0, size_mean=1.5),
                            em_variants=dict(select_p=59.0, vote=54.0), timing=dict(total_s_per_example=0.9), bytes=dict(mean=400.0))
    json.dump(s, open(os.path.join(d, 'summary.json'), 'w'))
    return d


def trained(td, seed, recv_steps=2500, ver_steps=1250, gnorm=('1.20', '0.80'), change=5, spans=((0, 10000), (10000, 20000)), gen_reader=None, ver_reader=None, ver_cands=None, msg='par/a', match=True,
            gen_complete=True, ckpt=True, tag='', smoke=False, gen_msg=None, tsend='t' * 64, gen_tsend=None):
    """the recv / gen / ver runs of one seed -> (dirs, (recv sha, ver sha))"""
    def run(name, job, body, blob=None, log=None, cands=None):
        d = os.path.join(td, f'{name}{tag}-s{seed}')
        os.makedirs(d)
        if blob is not None and ckpt:
            open(os.path.join(d, 'trainable.pt'), 'wb').write(blob)
        if log is not None:
            open(os.path.join(d, 'log.txt'), 'w').write(log)
        if cands is not None:
            open(os.path.join(d, 'cands_train.json'), 'w').write(cands)
        gen = job == 'gen'
        json.dump(dict(dict(prereg='D8-98', job=job, seed=seed, msg=((gen_msg or msg) if gen else msg), complete=True, smoke=smoke, tsend=dict(sha256=((gen_tsend or tsend) if gen else tsend)),
                            config=dict(gpu='G', batch=4, lr_recv=1e-4, lr_verify=1e-4)), **body), open(os.path.join(d, 'summary.json'), 'w'))
        return d

    def tr(done, planned):
        return dict(steps_done=done, steps_planned=planned, stopped=(None if done == planned else 'soft time stop'), seconds=100.0, step_time_s=2.3, loss_first100=0.7, loss_last100=0.3, complete=done == planned)
    ch = dict(tensors=10, changed=change, max_abs=(0.01 if change else 0.0))
    rlog = '\n'.join(f'2026 recv/N4/s{seed} step {k}/2500 loss 0.5 agents [] lr 1e-4 gnorm {g}  2.3 s/step' for k, g in zip((50, 100), gnorm)) + '\n2026 a line about gnorm without a step\n'
    vlog = f'2026 verify/N4/s{seed} step 50/1250 loss 0.5 lr 1e-4 gnorm 1.99 p_pos 0.7\n'
    rd = run('PA-RECV', 'recv', dict(train=tr(recv_steps, 2500), change=ch, match=(dict(path='x') if match else None), val_readout=dict(em_agent=[57.0, 58.0])), blob=f'reader {seed}{tag}'.encode(), log=rlog)
    rsha = PJ.sha_of(os.path.join(rd, 'trainable.pt')) if ckpt else 'none'
    gds = []
    for k, (a, b) in enumerate(spans):
        text = f'cands {seed} {k}{tag}'
        gds.append(run(f'PA-GEN{k + 1}', 'gen', dict(rows=dict(row_from=a, row_to=b, n=b - a), n_rows=b - a, complete=(gen_complete or k > 0), gen=dict(union_any_correct=80.0, s_per_example=0.4),
                                                      recv_from=dict(sha256=gen_reader or rsha)), cands=text))
    csha = [PJ.sha_of(os.path.join(g, 'cands_train.json')) for g in gds]
    vd = run('PA-VER', 'ver', dict(train=tr(ver_steps, 1250), change=ch, match=(dict(path='y') if match else None), recv_from=dict(sha256=ver_reader or rsha),
                                   cands=[dict(sha256=x) for x in (ver_cands or csha)]), blob=f'verifier {seed}{tag}'.encode(), log=vlog)
    vsha = PJ.sha_of(os.path.join(vd, 'trainable.pt')) if ckpt else 'none'
    return [rd] + gds + [vd], (rsha, vsha)


def ceil(td, name, seed, val, fresh):
    d = os.path.join(td, name)
    os.makedirs(d)
    json.dump(dict(job='ceil_read', seed=seed, val=dict(all=dict(em=val)), fresh=dict(all=dict(em=fresh))), open(os.path.join(d, 'summary.json'), 'w'))
    return d


def scene(td, seed, d_val=4, rt_fresh=122, z_fresh=120, tkw=None, rt_reader=None, pfkw=None, zkw=None, tag=''):
    """Z par/a 60.0 on VAL; RT par/a = Z + d_val questions (negative: minus); PF par/g 59.0"""
    base = oks(120)
    rt = oks(120, extra=range(120, 120 + d_val)) if d_val >= 0 else oks(120, drop=range(0, -d_val))
    dirs, shas = trained(td, seed, tag=tag, **(tkw or {}))
    z = ev(td, f'Z{tag}-s{seed}', seed, dict(val={'par/a': base, 'par/k2': oks(120, extra=(130,))}, fresh={'par/a': oks(z_fresh), 'par/k2': oks(z_fresh)}), OLD, **(zkw or {}))
    ra = ev(td, f'RTa{tag}-s{seed}', seed, dict(val={'par/a': rt}, fresh={'par/a': oks(rt_fresh)}), rt_reader or shas)
    rr = ev(td, f'RTr{tag}-s{seed}', seed, dict(val={'par/k2': oks(121), 'par/o': oks(126), 'par/n': oks(110)}), rt_reader or shas)
    pf = ev(td, f'PF{tag}-s{seed}', seed, dict(val={'par/g': oks(118), 'par/gp': oks(121), 'par/o': oks(124)}), OLD, **(pfkw or {}))
    return dict(z=[z], rt=[ra, rr], train=dirs, pf=[pf])


def run(scenes, read=None, out=None):
    argv = []
    for k in ('z', 'rt', 'train', 'pf'):
        argv += [f'--{k}'] + [d for s in scenes for d in s[k]]
    if read:
        argv += ['--read'] + read
    if out:
        argv += ['--out', out]
    return PJ.main(argv)


def test_helpers():
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, 'log.txt')
        open(p, 'w').write('x recv/N4/s1 step 50/100 loss 1 gnorm 0.00  1.4 s/step\nx recv/N4/s1 step 100/100 loss 1 gnorm 2.50 a\nx verify/N4/s1 step 9/9 loss 2 gnorm 7.00\nrecv/ no step gnorm 9\n')
        assert PJ.log_stats(td, 'recv/') == dict(lines=2, gnorm_min=0.0, gnorm_median=1.25, gnorm_max=2.5, zero_lines=1)
        assert PJ.log_stats(td, 'verify/')['lines'] == 1 and PJ.log_stats(td, 'tsend/') == dict(lines=0) and PJ.log_stats(os.path.join(td, 'none'), 'recv/') is None
    a = {'q': dict(sent=[dict(silent=False, text='a', none_logp=-1.0), dict(silent=True, text='b', none_logp=-0.5)])}
    b = {'q': dict(sent=[dict(silent=False, text='a', none_logp=-1.0), dict(silent=False, text='c', none_logp=-0.5)])}
    assert PJ.sender_agreement(a, b) == dict(slots=2, same_scalar=100.0, both_sent=1, same_text=100.0)
    b['q']['sent'][0].update(text='z', none_logp=-1.5)
    assert PJ.sender_agreement(a, b) == dict(slots=2, same_scalar=50.0, both_sent=1, same_text=0.0)
    a['q']['sent'][0]['silent'] = True
    assert PJ.sender_agreement(a, b)['same_text'] is None
    m = {'q1': dict(sent=[dict(silent=False, text='ab', n_tok=3), dict(silent=True, text='long text', n_tok=0)]), 'q2': dict(sent=[dict(silent=False, text='abcd', n_tok=5), dict(silent=False, text='é', n_tok=1)])}
    assert PJ.message_size(m) == dict(slots=4, sent=3, tokens_per_sent=3.0, bytes_per_sent=8.0 / 3, bytes_per_question=4.0)
    assert PJ.message_size({'q': dict(sent=[dict(silent=True, text='x', n_tok=0)])}) == dict(slots=1, sent=0, tokens_per_sent=None, bytes_per_sent=None, bytes_per_question=0.0)


def test_labels():
    with tempfile.TemporaryDirectory() as td:
        # ---- exactly +2.0 on both seeds, fresh not below Z: ADDS, POSITIVE; BEATS needs read/all + 1.0 on VAL and read/all on fresh
        sc = [scene(td, 1), scene(td, 2)]
        rd = [ceil(td, 'READ-1', 1, 61.0, 61.0), ceil(td, 'READ-2', 2, 61.0, 61.0)]
        out = os.path.join(td, 'o.json')
        res, b = run(sc, rd, out)
        r = res[1]
        assert r['em']['z']['val']['par/a'] == 60.0 and r['em']['rt']['val']['par/a'] == 62.0 and r['em']['pf']['val']['par/g'] == 59.0
        p = r['paired_val']['RT par/a - Z par/a']
        assert abs(p['d'] - 2.0) < 1e-9 and (p['won'], p['lost'], p['n']) == (4, 0, N) and p['ci'][0] > 0
        assert abs(r['paired_val']['RT par/a - RT par/n']['d'] - 7.0) < 1e-9 and abs(r['paired_val']['Z par/a - PF par/g']['d'] - 1.0) < 1e-9
        assert r['training_problems'] == [] and r['rt_label_allowed'] and r['gate_label_allowed']
        assert r['messages']['z']['val']['par/a']['tokens_per_sent'] == 6.0 and r['messages']['rt']['val']['par/n']['sent'] == 0 and r['messages']['pf']['val']['par/g']['sent'] == N
        assert r['checks']['rt_loaded_trained'] and r['checks']['z_is_old_reader'] and r['checks']['z_rt_windows']['same_slots'] == 100.0 and r['checks']['z_pf_sender']['same_scalar'] == 100.0
        assert r['training']['recv']['log'] == dict(lines=2, gnorm_min=0.8, gnorm_median=1.0, gnorm_max=1.2, zero_lines=0) and r['training']['recv']['share'] == 1.0
        assert r['labels'] == dict(primary='READER-RETRAIN-ADDS-BELIEF-N4', positive=True, beats_centralized=True, always_send='ALWAYS-SEND-NEUTRAL-PAR-N4', top2='TOP2-GATE-NEUTRAL-PAR-N4')
        assert b == dict(primary='READER-RETRAIN-ADDS-BELIEF-N4', positive=True, beats_centralized=True, always_send='ALWAYS-SEND-NEUTRAL-PAR-N4', top2='TOP2-GATE-NEUTRAL-PAR-N4')
        assert json.load(open(out))['both'] == b
        # read/all: VAL needs + 1.0, fresh needs >=
        assert run(sc, [ceil(td, 'RA-1', 1, 61.5, 61.0), ceil(td, 'RA-2', 2, 61.0, 61.0)])[1]['beats_centralized'] is False
        assert run(sc, [ceil(td, 'RB-1', 1, 61.0, 61.0), ceil(td, 'RB-2', 2, 61.0, 61.5)])[1]['beats_centralized'] is False
        assert 'beats_centralized' not in run(sc)[0][1]['labels']
        assert 'beats_centralized' not in run(sc, [ceil(td, 'RC-3', 3, 61.0, 61.0)])[0][1]['labels']     # a read/all run of another seed is not used
        # one seed alone gives no label
        assert all(v is None for v in run(sc[:1], rd[:1])[1].values())


def test_thresholds_and_fresh():
    with tempfile.TemporaryDirectory() as td:
        k = [0]

        def one(**kw):
            k[0] += 1
            s = scene(td, 1, tag=f'-{k[0]}', **kw)
            return run([s])[0][1]
        assert one(d_val=3)['labels']['primary'] == 'READER-RETRAIN-NEUTRAL-BELIEF-N4'
        assert one(d_val=-3)['labels']['primary'] == 'READER-RETRAIN-NEUTRAL-BELIEF-N4'
        r = one(d_val=-4)
        assert r['labels']['primary'] == 'READER-RETRAIN-HURTS-BELIEF-N4' and r['labels']['positive'] is False
        assert one(d_val=4, rt_fresh=119)['labels']['primary'] == 'READER-RETRAIN-NEUTRAL-BELIEF-N4'      # ADDS needs fresh RT >= fresh Z
        assert one(d_val=4, rt_fresh=120)['labels']['primary'] == 'READER-RETRAIN-ADDS-BELIEF-N4'
        assert one(d_val=-4, rt_fresh=100)['labels']['primary'] == 'READER-RETRAIN-HURTS-BELIEF-N4'       # the fresh condition belongs to ADDS only
        r = one(d_val=1)
        assert r['labels']['positive'] is False and r['paired_val']['RT par/a - Z par/a']['ci'][0] <= 0.0   # 1 of 200: the interval reaches 0


def test_training_gates_the_label():
    with tempfile.TemporaryDirectory() as td:
        k = [0]

        def one(**kw):
            k[0] += 1
            s = scene(td, 1, tag=f'-{k[0]}', **kw)
            r = run([s])[0][1]
            return r['labels'], r['training_problems'], r
        NO = 'NO LABEL (training or checkpoint checks failed)'
        lab, bad, r = one(tkw=dict(recv_steps=2250))                              # exactly 90 %: judged
        assert lab['primary'] == 'READER-RETRAIN-ADDS-BELIEF-N4' and not bad and r['training']['recv']['stopped'] == 'soft time stop'
        for tkw, word in ((dict(recv_steps=2249), 'recv: 2249/2500'), (dict(ver_steps=1124), 'ver: 1124/1250'), (dict(gnorm=('1.20', '0.00')), 'gnorm 0 on 1 of 2'), (dict(change=0), 'did not change'),
                          (dict(spans=((0, 10000), (10001, 20000))), 'do not cover'), (dict(spans=((0, 10000),)), 'do not cover'), (dict(spans=((0, 10000), (10000, 19999))), 'do not cover'),
                          (dict(spans=((1, 10000), (10000, 20000))), 'do not cover'), (dict(gen_complete=False), 'do not cover'), (dict(gen_reader='q' * 64), 'another reader'),
                          (dict(ver_reader='q' * 64), 'another reader'), (dict(ver_cands=['q' * 64, 'r' * 64]), 'other candidate files'), (dict(msg='par/k2'), 'not par/a'), (dict(match=False), 'not checked'),
                          (dict(ckpt=False), 'cannot be checked'), (dict(smoke=True), '--smoke run'), (dict(gen_msg='par/k2'), 'candidates made with the messages par/k2'),
                          (dict(gen_tsend='u' * 64), 'different senders')):
            lab, bad, r = one(tkw=tkw)
            assert lab['primary'] == NO and lab['positive'] is None and any(word in x for x in bad), (tkw, bad)
            assert lab['always_send'] == 'ALWAYS-SEND-NEUTRAL-PAR-N4'               # the zero-training labels do not depend on the training
            assert not r['rt_label_allowed']
        # the evaluation must have loaded exactly the trained pair
        for rdr in (OLD, ('z' * 64, 'y' * 64)):
            lab, bad, r = one(rt_reader=rdr)
            assert lab['primary'] == NO and not bad and not r['checks']['rt_loaded_trained']
        lab, bad, r = one(tkw=dict(tsend='u' * 64))                               # the training runs loaded another sender than the evaluations
        assert lab['primary'] == NO and not bad and not r['checks']['train_sender_same'] and r['checks']['one_sender'] and r['training']['tsend'] == ['u' * 12]
        assert lab['always_send'] == 'ALWAYS-SEND-NEUTRAL-PAR-N4'
        # a training run of another seed is not this seed's
        s1, s2 = scene(td, 1, tag='-a'), scene(td, 2, tag='-b')
        mixed = dict(s1, train=s2['train'])
        res, _b = run([mixed])
        assert res[1]['labels']['primary'] == NO and 'one of each' in res[1]['training_problems'][0]
        # both seeds: one without a label -> no label
        res, b = run([scene(td, 1, tag='-c'), scene(td, 2, tag='-d', tkw=dict(change=0))])
        assert b['primary'].startswith('NO LABEL') and b['positive'] is None and b['always_send'] == 'ALWAYS-SEND-NEUTRAL-PAR-N4'
        res, b = run([scene(td, 1, tag='-e'), scene(td, 2, tag='-f', d_val=3)])
        assert b['primary'].startswith('NO LABEL (the seeds disagree') and b['positive'] is False       # 3 of 200: the interval reaches 0


def test_gate_labels():
    with tempfile.TemporaryDirectory() as td:
        k = [0]

        def one(**kw):
            k[0] += 1
            s = scene(td, 1, tag=f'-{k[0]}', **kw)
            r = run([s])[0][1]
            return r['labels'], r
        RO = 'READOUT ONLY (Z and PF are not the same sender run for run)'
        lab, r = one()
        assert lab['always_send'] == 'ALWAYS-SEND-NEUTRAL-PAR-N4' and lab['top2'] == 'TOP2-GATE-NEUTRAL-PAR-N4'
        for kw in (dict(pfkw=dict(lp_shift=-1e-4)), dict(pfkw=dict(text_tag='v')), dict(pfkw=dict(gpu='H')), dict(pfkw=dict(tsend='u' * 64)), dict(zkw=dict(limit=100))):
            lab, r = one(**kw)
            assert lab['always_send'] == RO == lab['top2'] and not r['gate_label_allowed'], kw
        lab, r = one(pfkw=dict(tsend='u' * 64))
        assert lab['primary'].startswith('NO LABEL')                               # two senders: nothing is comparable
        # thresholds: PF par/g 59.0; Z par/a 61.0 -> +2.0
        s = scene(td, 1, tag='-t')
        z2 = ev(td, 'Z-t2', 1, dict(val={'par/a': oks(122), 'par/k2': oks(114)}, fresh={'par/a': oks(120), 'par/k2': oks(120)}), OLD)
        r = run([dict(s, z=[z2])])[0][1]
        assert r['labels']['always_send'] == 'ALWAYS-SEND-ADDS-PAR-N4' and r['labels']['top2'] == 'TOP2-GATE-HURTS-PAR-N4'
