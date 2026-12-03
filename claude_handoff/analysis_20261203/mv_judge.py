"""mv_judge.py <run dir of seed 342101> <run dir of seed 342202> [<out.json>] : the MV criteria of D8-98 appendix 20, from the per-question records.

Written 2026-12-03 before any formal MV run (appendix 21, checklist item 5). CPU only, no model. Reads preds_{val,fresh}_mv_k64.json and
summary.json of each run. Reference numbers are those of appendices 16 (B-PTR ptr/k64 ver_sum) and 19 (same-base centralized reader B4q).
The paired bootstrap is MV against ver_sum_base of the SAME run and questions (10,000 resamples, fixed seed)."""
import json
import os
import sys

import numpy as np

REF = {342101: dict(val=60.10, fresh=58.20), 342202: dict(val=60.50, fresh=58.30)}
B4Q = {342101: dict(val=63.3, fresh=62.6), 342202: dict(val=63.0, fresh=61.2)}
TOL = 0.3


def boot(d, n=10000, seed=20261203):
    rng = np.random.default_rng(seed)
    d = np.asarray(d, dtype=float)
    idx = rng.integers(0, len(d), size=(n, len(d)))
    m = 100.0 * d[idx].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def one(run):
    s = json.load(open(os.path.join(run, 'summary.json'), encoding='utf-8'))
    seed = int(s['seed'])
    out = dict(seed=seed, run=run, complete=s.get('complete'), n_agents=s['n_agents'], l8_mv=s['scripts_sha']['l8_mv.py'][:12], ptr_layer=s['config']['ptr_layer'], k_win=s['config']['k_win'],
               limit_eval=s['config']['limit_eval'], gpu=s['config'].get('gpu'), views={sp: {k: v['sha256'][:16] for k, v in s['view_files'][sp].items()} for sp in ('val', 'fresh')})
    for sp in ('val', 'fresh'):
        recs = json.load(open(os.path.join(run, f'preds_{sp}_mv_k{s["config"]["k_win"]}.json'), encoding='utf-8'))
        ok = np.asarray([r['ok']['ver_sum'] for r in recs], dtype=float)
        okb = np.asarray([r['ok_base'] for r in recs], dtype=float)
        mv, base = 100.0 * float(ok.mean()), 100.0 * float(okb.mean())
        m = s[sp][f'mv/k{s["config"]["k_win"]}']['mv']
        if abs(mv - m['ver_sum']) > 1e-9 or abs(base - m['ver_sum_base']) > 1e-9:
            raise SystemExit(f'{run} {sp}: the records do not give the summary numbers')
        lo, hi = boot(ok - okb)
        repro = abs(base - REF[seed][sp]) <= TOL + 1e-9                    # 60.40 against 60.10 is "within 0.3" whatever the float rounding
        ref_used = REF[seed][sp] if repro else base
        out[sp] = dict(n=len(recs), mv=mv, base=base, ref=REF[seed][sp], repro_ok=repro, ref_used=ref_used, d_ref_used=mv - ref_used, d_paired=mv - base, ci_paired=(lo, hi), b4q=B4Q[seed][sp], d_b4q=mv - B4Q[seed][sp],
                       base_any=m['base_any'], ext_any=m['ext_any'], base_size=m['base_size'], ext_size=m['ext_size'], cond_select=m['cond_select'], cond_select_base=m['cond_select_base'],
                       rescuable=m['rescuable'], pick_extra=m['pick_extra'], lost=m['base_right_mv_wrong'], won=m['mv_right_base_wrong'], per_view=m['per_view'], auroc=m['auroc'], ref_cmp=m.get('ref'),
                       verify_s=s[sp][f'mv/k{s["config"]["k_win"]}']['timing']['verify_s_per_example'], extra_strings_wire_bytes=m.get('extra_strings_wire_bytes'))
    v, f = out['val'], out['fresh']
    out['adds'] = bool(v['d_ref_used'] >= 2.0 and f['d_ref_used'] >= 0.0)
    out['matches_centralized'] = bool(v['mv'] >= v['b4q'] - 1.0 and f['mv'] >= f['b4q'] - 1.0)
    if out['adds'] or out['matches_centralized']:
        out['label'] = '+'.join(x for x, y in (('MULTIVIEW-ADDS', out['adds']), ('MULTIVIEW-MATCHES-CENTRALIZED', out['matches_centralized'])) if y)
    elif v['d_ref_used'] <= -1.0:
        out['label'] = 'MULTIVIEW-HURTS'
    elif v['d_ref_used'] < 2.0:
        out['label'] = 'MULTIVIEW-NEUTRAL'
    else:
        out['label'] = 'VAL >= +2.0 but fresh < 0 (no label of appendix 20 applies)'
    return out


def main(argv):
    argv = list(argv)
    out_json = argv.pop() if argv and argv[-1].endswith('.json') else None
    res = [one(r) for r in argv]
    for o in res:
        print(f"== seed {o['seed']} ({o['run']}; {o['gpu']}; l8_mv {o['l8_mv']}; N {o['n_agents']}; pointer layer {o['ptr_layer']}; window {o['k_win']}; limit {o['limit_eval']}; complete {o['complete']})")
        print('   view files', o['views'])
        for sp in ('val', 'fresh'):
            x = o[sp]
            print(f"   {sp:5s} n {x['n']}: MV {x['mv']:.2f} | base union {x['base']:.2f} (REF {x['ref']:.2f}, {'reproduced' if x['repro_ok'] else 'NOT reproduced: in-run base used'}) | MV - reference {x['d_ref_used']:+.2f} | "
                  f"paired MV - base {x['d_paired']:+.2f} [{x['ci_paired'][0]:+.2f}, {x['ci_paired'][1]:+.2f}] | B4q {x['b4q']:.1f} ({x['d_b4q']:+.2f})")
            print(f"         union any {x['base_any']:.2f} -> {x['ext_any']:.2f}, size {x['base_size']:.2f} -> {x['ext_size']:.2f}; selected | any: {x['cond_select_base']:.1f} -> {x['cond_select']:.1f}; rescuable {x['rescuable']}; "
                  f"picks an extra {x['pick_extra']}; base right -> MV wrong {x['lost']}, base wrong -> MV right {x['won']}; AUROC {x['auroc']}; verify s/question {x['verify_s']:.3f}")
            print(f"         per view {x['per_view']}")
            print(f"         against the saved B-PTR {x['ref_cmp']}")
        print(f"   -> {o['label']}")
    if len(res) == 2 and {o['seed'] for o in res} == set(REF):
        both = lambda k: all(o[k] for o in res)       # noqa: E731
        labels = {o['label'] for o in res}
        print(f"BOTH SEEDS: MULTIVIEW-ADDS {'MET' if both('adds') else 'not met'}; MULTIVIEW-MATCHES-CENTRALIZED {'MET' if both('matches_centralized') else 'not met'}; "
              f"labels {[o['label'] for o in res]}{'' if len(labels) == 1 else ' (the seeds disagree: no label holds for both)'}")
    if out_json:
        json.dump(res, open(out_json, 'w'), indent=1)


if __name__ == '__main__':
    main(sys.argv[1:])
