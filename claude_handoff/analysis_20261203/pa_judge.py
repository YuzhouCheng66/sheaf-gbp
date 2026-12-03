"""pa_judge.py --z <PA-Z run> [...] --rt <PA-RTa / PA-RTr run> [...] --train <PA-RECV / PA-GEN1 / PA-GEN2 / PA-VER run> [...]
               [--pf <PF run> ...] [--tsup <CEIL-ORW-tsup s1> <s2>] [--read <CEIL-READ s1> <s2>] [--out x.json]

The labels of D8-98 appendix 38 (PA; corrected by appendix 39) from the per-question records. Written 2026-12-03 before any formal PA
run. CPU only, no model. The evaluation runs are l8_pf-format runs (summary.json, preds_<split>_<content>_<gate>.json); Z = the D8-97
reader (= B0, appendix 39) and verifier, RT = the reader and verifier trained on the par/a windows. All differences are paired by question
on VAL (sum-verifier EM, ok['ver_sum']), 10,000 bootstrap resamples (pf_judge.boot).
  primary   READER-RETRAIN-{ADDS,HURTS,NEUTRAL}-BELIEF-N4   RT par/a - Z par/a (threshold 2.0); ADDS also needs RT par/a >= Z par/a on fresh
            READER-RETRAIN-POSITIVE-N4                       the 95 % interval of that difference lies above 0
            RETRAINED-POINTER-BEATS-CENTRALIZED-N4           RT par/a >= read/all + 1.0 on VAL and >= read/all on fresh
            No RT label for a seed whose recv or ver job did less than 90 % of its planned steps, did not move its adapter, or whose
            evaluation did not load exactly those checkpoints.
  gates     ALWAYS-SEND-{...}-PAR-N4   Z par/a - PF par/g        TOP2-GATE-{...}-PAR-N4   Z par/k2 - PF par/g
            (zero training; a label only when Z and PF ran on the same GPU with the same checkpoints and their sender records agree on
            every slot; otherwise a readout)
  readouts  RT par/k2, par/o, par/n; RT par/a against PF par/gp, par/o and the oracle windows tsup; round-1 agents, union, select_p, vote,
            timings, bytes, by question type; the training logs (steps, loss, gnorm, parameter change)
A label holds only when both seeds give it."""
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pf_judge as J  # noqa: E402

MIN_STEPS = 0.9
EPS = J.EPS
PAIRS = (('RT par/a - Z par/a', ('rt', 'par/a'), ('z', 'par/a')),
         ('Z par/a - PF par/g', ('z', 'par/a'), ('pf', 'par/g')), ('Z par/k2 - PF par/g', ('z', 'par/k2'), ('pf', 'par/g')), ('Z par/a - PF par/gp', ('z', 'par/a'), ('pf', 'par/gp')),
         ('Z par/a - Z par/k2', ('z', 'par/a'), ('z', 'par/k2')), ('PF par/o - Z par/a', ('pf', 'par/o'), ('z', 'par/a')),
         ('RT par/a - RT par/n', ('rt', 'par/a'), ('rt', 'par/n')), ('RT par/a - RT par/k2', ('rt', 'par/a'), ('rt', 'par/k2')), ('RT par/o - RT par/a', ('rt', 'par/o'), ('rt', 'par/a')),
         ('RT par/k2 - Z par/k2', ('rt', 'par/k2'), ('z', 'par/k2')), ('RT par/o - PF par/o', ('rt', 'par/o'), ('pf', 'par/o')),
         ('RT par/a - PF par/gp', ('rt', 'par/a'), ('pf', 'par/gp')), ('RT par/a - PF par/g', ('rt', 'par/a'), ('pf', 'par/g')),
         ('tsup - RT par/a', ('x', 'tsup'), ('rt', 'par/a')), ('tsup - Z par/a', ('x', 'tsup'), ('z', 'par/a')))


def sha_of(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 20), b''):
            h.update(blk)
    return h.hexdigest()


def log_stats(d, role):
    """the training log of a run: the gnorm of every logged step of `role` (appendix 39: it must be read)"""
    p = os.path.join(d, 'log.txt')
    if not os.path.exists(p):
        return None
    pat = re.compile(r'\s' + re.escape(role) + r'\S* step \d+/\d+ .* gnorm ([0-9.eE+-]+|nan|inf)')
    g = [float(m.group(1)) for ln in open(p, encoding='utf-8') for m in [pat.search(ln)] if m]
    if not g:
        return dict(lines=0)
    return dict(lines=len(g), gnorm_min=float(np.min(g)), gnorm_median=float(np.median(g)), gnorm_max=float(np.max(g)), zero_lines=int(sum(x == 0.0 for x in g)))


def load_train(dirs):
    """-> {seed: {job: [summary with its run dir]}}"""
    out = {}
    for d in dirs:
        s = json.load(open(os.path.join(d, 'summary.json'), encoding='utf-8'))
        if s.get('prereg') != 'D8-98' or s.get('job') not in ('recv', 'gen', 'ver'):
            raise SystemExit(f'{d}: not a recv / gen / ver run of l8_pa.py')
        s['_dir'] = d
        f = os.path.join(d, 'trainable.pt')
        s['_ckpt_sha'] = sha_of(f) if os.path.exists(f) else None
        s['_log'] = log_stats(d, dict(recv='recv/', ver='verify/').get(s['job'], 'none'))
        out.setdefault(int(s['seed']), {}).setdefault(s['job'], []).append(s)
    return out


def check_training(tr):
    """the training runs of one seed -> (facts, problems). A problem means no RT label for the seed."""
    facts, bad = {}, []
    recv, ver, gens = tr.get('recv', []), tr.get('ver', []), tr.get('gen', [])
    if len(recv) != 1 or len(ver) != 1:
        return dict(n_recv=len(recv), n_ver=len(ver)), [f'{len(recv)} recv and {len(ver)} ver runs (one of each is needed)']
    r, v = recv[0], ver[0]
    for name, s in (('recv', r), ('ver', v)):
        t, ch, lg = s['train'], s['change'], s['_log']
        share = t['steps_done'] / max(1, t['steps_planned'])
        facts[name] = dict(run=s['_dir'], msg=s['msg'], steps_done=t['steps_done'], steps_planned=t['steps_planned'], share=share, stopped=t.get('stopped'), seconds=t['seconds'], step_time_s=t.get('step_time_s'),
                           loss_first100=t['loss_first100'], loss_last100=t['loss_last100'], change=ch, log=lg, match=bool(s.get('match')), ckpt_sha=s['_ckpt_sha'], gpu=s['config'].get('gpu'),
                           batch=s['config']['batch'], lr=s['config']['lr_recv' if name == 'recv' else 'lr_verify'], val_readout=s.get('val_readout'))
        if share < MIN_STEPS - EPS:
            bad.append(f'{name}: {t["steps_done"]}/{t["steps_planned"]} steps (< 90 %)')
        if ch['tensors'] == 0 or ch['changed'] == 0 or not ch['max_abs'] > 0.0:
            bad.append(f'{name}: the adapter did not change ({ch})')
        if lg is None or not lg.get('lines'):
            bad.append(f'{name}: no gnorm lines in the log')
        elif lg['zero_lines'] > 0:
            bad.append(f'{name}: gnorm 0 on {lg["zero_lines"]} of {lg["lines"]} logged steps')
        if not s.get('match'):
            bad.append(f'{name}: the hyper-parameters were not checked against the D8-97 run (--match-from)')
        if s['msg'] != 'par/a':
            bad.append(f'{name}: trained on {s["msg"]}, not par/a')
    for name, x in [('recv', r), ('ver', v)] + [(f'gen from row {g["rows"]["row_from"]}', g) for g in gens]:
        if x.get('smoke'):
            bad.append(f'{name}: a --smoke run (not formal)')
        if x['msg'] != 'par/a' and name.startswith('gen'):
            bad.append(f'{name}: candidates made with the messages {x["msg"]}, not par/a')
    facts['tsend'] = sorted({str((x.get('tsend') or {}).get('sha256'))[:12] for x in [r, v] + gens})
    if len(facts['tsend']) != 1:
        bad.append(f'the training runs loaded different senders: {facts["tsend"]}')
    rsha = r['_ckpt_sha']
    facts['gen'] = [dict(run=g['_dir'], rows=g['rows'], n_rows=g['n_rows'], complete=g['complete'], union_any=g['gen']['union_any_correct'], s_per_example=g['gen']['s_per_example'], recv=g['recv_from']['sha256'][:12])
                    for g in sorted(gens, key=lambda g: g['rows']['row_from'])]
    spans = [(g['rows']['row_from'], g['rows']['row_from'] + g['n_rows']) for g in sorted(gens, key=lambda g: g['rows']['row_from'])]
    if not gens or any(not g['complete'] for g in gens) or spans[0][0] != 0 or any(a[1] != b[0] for a, b in zip(spans, spans[1:])) or spans[-1][1] != 20000:
        bad.append(f'gen: the candidate runs do not cover the 20,000 training rows once: {spans}')
    if rsha is None or v['_ckpt_sha'] is None:
        bad.append('the checkpoints are not next to the summaries: which reader made the candidates cannot be checked')
    else:
        if any(g['recv_from']['sha256'] != rsha for g in gens):
            bad.append('gen: candidates made by another reader')
        if v['recv_from']['sha256'] != rsha:
            bad.append('ver: started from another reader')
        got = sorted(c['sha256'] for c in v['cands'])
        want = sorted(sha_of(os.path.join(g['_dir'], 'cands_train.json')) for g in gens if os.path.exists(os.path.join(g['_dir'], 'cands_train.json')))
        facts['cands_checked'] = bool(len(want) == len(gens))
        if facts['cands_checked'] and got != want:
            bad.append('ver: trained on other candidate files')
    return facts, bad


def sender_agreement(ra, rb):
    """two runs of the same sender on the same questions: the share of slots with the same onset scalar, and (where both sent) the same text"""
    n = same_lp = both = same_text = 0
    for i in ra:
        for x, y in zip(ra[i]['sent'], rb[i]['sent']):
            n += 1
            same_lp += int(x.get('none_logp') == y.get('none_logp'))
            if not x['silent'] and not y['silent']:
                both += 1
                same_text += int(x['text'] == y['text'])
    return dict(slots=n, same_scalar=100.0 * same_lp / max(1, n), both_sent=both, same_text=(100.0 * same_text / both if both else None))


def message_size(recs):
    """what the agents of one configuration sent: tokens and UTF-8 bytes per sent window, and bytes per question (all agents; a silent agent sends nothing)"""
    tok, byt, per_q, n = [], [], [], 0
    for r in recs.values():
        q = 0
        for x in r['sent']:
            n += 1
            if not x['silent']:
                b = len(str(x['text']).encode('utf-8'))
                tok.append(int(x['n_tok']))
                byt.append(b)
                q += b
        per_q.append(q)
    return dict(slots=n, sent=len(tok), tokens_per_sent=(float(np.mean(tok)) if tok else None), bytes_per_sent=(float(np.mean(byt)) if byt else None), bytes_per_question=float(np.mean(per_q)) if per_q else None)


def judge_seed(seed, src, sums, info, facts, bad, tsup_dir, read_dir):
    """src = {'z' | 'rt' | 'pf': {split: {config: {id: record}}}}"""
    out = dict(seed=seed, em={k: {sp: {c: 100.0 * float(np.mean(list(J.ok_of(r).values()))) for c, r in src[k][sp].items()} for sp in src[k]} for k in src}, training=facts, training_problems=bad)
    V = {(k, c): J.ok_of(r) for k in src for c, r in src[k].get('val', {}).items()}
    types = {}
    for k in src:
        for r in next(iter(src[k].get('val', {}).values()), {}).values():
            types[r['id']] = str(r.get('type'))
    read = {}
    if read_dir:
        rs = json.load(open(os.path.join(read_dir, 'summary.json'), encoding='utf-8'))
        if int(rs['seed']) != seed or rs.get('job') != 'ceil_read':
            raise SystemExit(f'{read_dir}: not the ceil_read run of seed {seed}')
        read = dict(val=rs['val']['all']['em'], fresh=rs['fresh']['all']['em'])
        out['read_all'] = read
    if tsup_dir:
        ts = json.load(open(os.path.join(tsup_dir, 'summary.json'), encoding='utf-8'))
        if int(ts['seed']) != seed or ts.get('job') != 'ceil_orw':
            raise SystemExit(f'{tsup_dir}: not the ceil_orw run of seed {seed}')
        V[('x', 'tsup')] = {r['id']: float(r['ok']['ver_sum']) for r in json.load(open(os.path.join(tsup_dir, 'preds_val_orw_tsup.json'), encoding='utf-8'))}
        out['em'].setdefault('x', {}).setdefault('val', {})['tsup'] = 100.0 * float(np.mean(list(V[('x', 'tsup')].values())))
    cmp_ = {}
    for name, x, y in PAIRS:
        if x in V and y in V:
            cmp_[name] = J.paired(V[x], V[y])
            cmp_[name]['by_type'] = {t: 100.0 * float(np.mean([V[x][i] - V[y][i] for i in V[x] if types.get(i) == t])) for t in sorted(set(types.values()))}
    out['paired_val'] = cmp_
    # ---- which checkpoints the evaluations loaded, and where they ran
    chk = {}
    zi, ri, pi = info.get('z', []), info.get('rt', []), info.get('pf', [])
    chk['z_reader'] = sorted({(i['recv'], i['verify']) for i in zi})
    chk['pf_reader'] = sorted({(i['recv'], i['verify']) for i in pi})
    chk['rt_reader'] = sorted({(i['recv'], i['verify']) for i in ri})
    chk['gpus'] = {k: sorted({str(i['gpu']) for i in info.get(k, [])}) for k in ('z', 'rt', 'pf')}
    chk['tsend'] = sorted({i['tsend'] for k in ('z', 'rt', 'pf') for i in info.get(k, [])})
    chk['limits'] = sorted({str(i['limit_eval']) for k in ('z', 'rt', 'pf') for i in info.get(k, [])})
    want = (str(facts.get('recv', {}).get('ckpt_sha'))[:12], str(facts.get('ver', {}).get('ckpt_sha'))[:12])
    chk['rt_loaded_trained'] = bool(ri and chk['rt_reader'] == [want])
    chk['z_is_old_reader'] = bool(zi and len(chk['z_reader']) == 1 and chk['z_reader'][0] != want and (not pi or chk['pf_reader'] == chk['z_reader']))
    chk['one_sender'] = bool(len(chk['tsend']) == 1 and chk['limits'] == ['0'])
    chk['train_sender_same'] = bool(facts.get('tsend', chk['tsend']) == chk['tsend'])     # the reader, the candidates and the verifier were made with the evaluations' sender
    val = {k: src[k].get('val', {}) for k in src}
    if 'par/a' in val.get('z', {}) and 'par/a' in val.get('rt', {}):
        chk['z_rt_windows'] = J.same_windows(val['z']['par/a'], val['rt']['par/a'])
        chk['z_rt_sender'] = sender_agreement(val['z']['par/a'], val['rt']['par/a'])
    if 'par/a' in val.get('z', {}) and 'par/g' in val.get('pf', {}):
        chk['z_pf_sender'] = sender_agreement(val['z']['par/a'], val['pf']['par/g'])
    if 'par/o' in val.get('rt', {}) and 'par/o' in val.get('pf', {}):
        chk['rt_pf_oracle_windows'] = J.same_windows(val['rt']['par/o'], val['pf']['par/o'])
    out['checks'] = chk
    # ---- labels
    lab, fr = {}, {k: out['em'][k].get('fresh', {}) for k in out['em']}
    rt_ok = bool(not bad and chk['rt_loaded_trained'] and chk['z_is_old_reader'] and chk['one_sender'] and chk['train_sender_same'])
    out['rt_label_allowed'] = rt_ok
    p = cmp_.get('RT par/a - Z par/a')
    if p and 'par/a' in fr.get('rt', {}) and 'par/a' in fr.get('z', {}):
        l3 = J.three(p['d'], 'READER-RETRAIN', '-BELIEF-N4')
        if 'ADDS' in l3 and fr['rt']['par/a'] < fr['z']['par/a'] - EPS:
            l3 = 'READER-RETRAIN-NEUTRAL-BELIEF-N4'                           # the fresh condition of the primary criterion
        lab['primary'] = l3 if rt_ok else 'NO LABEL (training or checkpoint checks failed)'
        lab['positive'] = bool(p['ci'][0] > 0.0) if rt_ok else None
        if read:
            lab['beats_centralized'] = bool(out['em']['rt']['val']['par/a'] >= read['val'] + 1.0 - EPS and fr['rt']['par/a'] >= read['fresh'] - EPS) if rt_ok else None
    zs = chk.get('z_pf_sender')
    gate_ok = bool(zs and zs['same_scalar'] == 100.0 and zs['same_text'] in (100.0, None) and chk['z_is_old_reader'] and chk['one_sender'] and chk['gpus']['z'] == chk['gpus']['pf'] and len(chk['gpus']['z']) == 1)
    out['gate_label_allowed'] = gate_ok
    for key, name, pair in (('always_send', 'ALWAYS-SEND', 'Z par/a - PF par/g'), ('top2', 'TOP2-GATE', 'Z par/k2 - PF par/g')):
        if pair in cmp_:
            lab[key] = J.three(cmp_[pair]['d'], name, '-PAR-N4') if gate_ok else 'READOUT ONLY (Z and PF are not the same sender run for run)'
    out['labels'] = lab
    out['windows'] = {k: {sp: {c: sums[k][sp][c].get('windows') for c in sums[k][sp]} for sp in sums[k]} for k in sums}
    out['messages'] = {k: {sp: {c: message_size(r) for c, r in src[k][sp].items()} for sp in src[k]} for k in src}
    out['round1'] = {k: {sp: {c: dict(em_agent=[float(x) for x in sums[k][sp][c]['round1']['em_agent']], em_agent_mean=float(np.mean(sums[k][sp][c]['round1']['em_agent'])), either=sums[k][sp][c]['round1']['either_correct'],
                                      union=sums[k][sp][c]['union']['any_correct'], union_size=sums[k][sp][c]['union']['size_mean'], select_p=sums[k][sp][c]['em_variants']['select_p'],
                                      vote=sums[k][sp][c]['em_variants']['vote'], timing=sums[k][sp][c]['timing'], bytes=sums[k][sp][c].get('bytes')) for c in sums[k][sp]} for sp in sums[k]} for k in sums}
    return out


def both(per_seed):
    seeds = sorted(per_seed)
    out = {}
    for k in ('primary', 'positive', 'beats_centralized', 'always_send', 'top2'):
        vals = [per_seed[s]['labels'].get(k) for s in seeds]
        if len(seeds) < 2 or any(v is None for v in vals):
            out[k] = None
        elif isinstance(vals[0], bool):
            out[k] = bool(all(vals))
        elif any(v.startswith(('NO LABEL', 'READOUT ONLY')) for v in vals):
            out[k] = 'NO LABEL (' + ' / '.join(vals) + ')'
        else:
            out[k] = vals[0] if len(set(vals)) == 1 else 'NO LABEL (the seeds disagree: ' + ' / '.join(vals) + ')'
    return out


def main(argv):
    z, argv = J.take(argv, '--z')
    rt, argv = J.take(argv, '--rt')
    trn, argv = J.take(argv, '--train')
    pf, argv = J.take(argv, '--pf')
    tsup, argv = J.take(argv, '--tsup')
    read, argv = J.take(argv, '--read')
    outp, argv = J.take(argv, '--out')
    if not z or argv:
        raise SystemExit(__doc__)
    L = {k: J.load_runs(d, 'pf') if d else ({}, {}, {}) for k, d in (('z', z), ('rt', rt), ('pf', pf))}
    tr = load_train(trn)

    def of_seed(dirs, seed):
        for d in dirs:
            if int(json.load(open(os.path.join(d, 'summary.json'), encoding='utf-8'))['seed']) == seed:
                return d
        return None
    res = {}
    for seed in sorted(L['z'][0]):
        src = {k: L[k][0][seed] for k in L if seed in L[k][0]}
        sums = {k: L[k][1][seed] for k in L if seed in L[k][1]}
        info = {k: L[k][2][seed] for k in L if seed in L[k][2]}
        facts, bad = check_training(tr.get(seed, {}))
        r = judge_seed(seed, src, sums, info, facts, bad, of_seed(tsup, seed), of_seed(read, seed))
        r['runs'] = info
        res[seed] = r
        print(f'== seed {seed}')
        for k in info:
            for i in info[k]:
                print(f"   {k:2s} run {i['run']} ({i['gpu']}; l8_pf {i['script']}; limit {i['limit_eval']}; peak {i['peak_gpu_gb']} GB; {i['total_s']} s): {i['configs']} on {i['splits']}; tsend {i['tsend']} recv {i['recv']} verify {i['verify']}")
        for name in ('recv', 'ver'):
            if name in facts:
                f = facts[name]
                print(f"   train {name}: {f['steps_done']}/{f['steps_planned']} steps ({100 * f['share']:.1f} %; {f['stopped']}), {f['seconds']:.0f} s, {f['step_time_s']} s/step; loss {f['loss_first100']:.4f} -> {f['loss_last100']:.4f}; "
                      f"change {f['change']}; gnorm {f['log']}; match {f['match']}; checkpoint {str(f['ckpt_sha'])[:12]}" + (f"; VAL round-1 readout {f['val_readout'] and f['val_readout']['em_agent']}" if name == 'recv' else ''))
        for g in facts.get('gen', []):
            print(f"   train gen: {g}")
        print(f"   training problems: {bad if bad else 'none'}")
        c = r['checks']
        print(f"   checks: RT loaded the trained pair {c['rt_loaded_trained']} ({c['rt_reader']}); Z is the D8-97 pair {c['z_is_old_reader']} ({c['z_reader']}; PF {c['pf_reader']}); one sender {c['one_sender']} ({c['tsend']}, limits {c['limits']}); GPUs {c['gpus']}")
        for k in ('z_rt_windows', 'z_rt_sender', 'z_pf_sender', 'rt_pf_oracle_windows'):
            if k in c:
                print(f"   checks: {k} {c[k]}")
        for k in r['em']:
            for sp in sorted(r['em'][k]):
                print(f"   {k:2s} {sp:5s} EM: " + '  '.join(f'{cf} {v:.2f}' for cf, v in r['em'][k][sp].items()) + (f"  | read/all {r['read_all'][sp]:.2f}" if 'read_all' in r else ''))
        for name, p in r['paired_val'].items():
            print(f"   {name:24s} {p['d']:+6.2f} [{p['ci'][0]:+.2f}, {p['ci'][1]:+.2f}] won {p['won']} lost {p['lost']} n {p['n']} | by type {({k: round(v, 2) for k, v in p['by_type'].items()})}")
        for k in r['round1']:
            for sp in sorted(r['round1'][k]):
                for cf, x in r['round1'][k][sp].items():
                    print(f"   {k:2s} {sp:5s} {cf}: round-1 agents {[round(v, 2) for v in x['em_agent']]} (mean {x['em_agent_mean']:.2f}) either {x['either']:.2f} union {x['union']:.2f} size {x['union_size']:.2f} select_p {x['select_p']:.2f} vote {x['vote']:.2f} "
                          f"| {x['timing'].get('total_s_per_example')} s/example")       # (the summary's `bytes` assumes k_ev-token windows: see `messages`)
                    print(f"         messages {r['messages'][k][sp][cf]}")
                    print(f"         windows {r['windows'][k][sp][cf]}")
        print(f"   RT label allowed {r['rt_label_allowed']}; gate label allowed {r['gate_label_allowed']}")
        print(f"   -> {r['labels']}")
    b = both(res)
    print('BOTH SEEDS:', b)
    if outp:
        json.dump(dict(per_seed={str(k): v for k, v in res.items()}, both=b), open(outp[0], 'w'), indent=1)
    return res, b


if __name__ == '__main__':
    main(sys.argv[1:])
