#!/usr/bin/env python
"""wa_plan.py <omsg_plan json> <r_t> <r_a> <r_n> <out json>      (Claude, 2026-12-03, D8-98 appendix 14; standard library only)

Budget of the WA lease (pointer window + answer text) from this machine's OMSG plan, which was measured on arm wi, and three time
ratios measured on ONE GPU with nothing else running:
  r_t = WA s/step / WI s/step      r_a = WA s/question of a pass WITH answers / WI s/question      r_n = the same for the pass without
With S, t, e, load, hard, soft, n_val, n_fresh, pre_n of the plan:
  final_wa  = 1.15 * e * (r_a * (2 * n_val + n_fresh) + r_n * n_val) + 120      val, fresh, shufa with answers; noa without
  soft_wa   = min(soft, floor(hard - final_wa))                                  never later than the plan's soft stop
  before_wa = load + 1.15 * e * (r_a + r_n) * pre_n + 30                         the two pre-readings
  expected  = floor((soft_wa - before_wa) / (r_t * t))                           steps that fit before the soft stop
Prints "<S> <soft_wa>" and writes the json. S is never changed here: when expected < S the run is launched anyway and the json says
fits_train false (appendix 13 flags a shortened run as "unequal steps"). expected < 500: prints nothing, exit 1 (not launched).
"""
import json
import math
import sys
import time


def plan(p, r_t, r_a, r_n):
    S, t, e = int(p['steps']), float(p['step_time_s']), float(p['eval_s_per_question'])
    load, hard, soft = float(p['load_s']), float(p['hard_s']), float(p['soft_s'])
    n_val, n_fresh, pre_n = int(p['n_val']), int(p['n_fresh']), int(p['pre_n'])
    if not (S > 0 and t > 0 and e > 0 and hard > soft > 0 and min(r_t, r_a, r_n) > 0):
        raise ValueError('the plan or the ratios are not positive')
    final_wa = 1.15 * e * (r_a * (2 * n_val + n_fresh) + r_n * n_val) + 120
    soft_wa = int(min(soft, math.floor(hard - final_wa)))
    before_wa = load + 1.15 * e * (r_a + r_n) * pre_n + 30
    t_wa = r_t * t
    expected = int(math.floor((soft_wa - before_wa) / t_wa))
    return dict(steps=S, soft_s=soft_wa, ok=expected >= 500, fits_train=expected >= S, expected_steps=expected, train_s_planned=S * t_wa,
                room_s=soft_wa - before_wa, final_eval_s=final_wa, before_s=before_wa, step_time_s=t_wa, hard_s=hard, plan_soft_s=soft,
                eval_s_with_answers=r_a * e, eval_s_without=r_n * e, ratios=dict(r_t=r_t, r_a=r_a, r_n=r_n),
                from_plan=dict(steps=S, step_time_s=t, eval_s_per_question=e, load_s=load, n_val=n_val, n_fresh=n_fresh, pre_n=pre_n))


def main(argv):
    src, r_t, r_a, r_n, dst = argv[0], float(argv[1]), float(argv[2]), float(argv[3]), argv[4]
    p = json.load(open(src, encoding='utf-8'))
    if not p.get('ok'):
        raise SystemExit(f'{src}: the OMSG plan is not ok')
    out = plan(p, r_t, r_a, r_n)
    out.update(plan_file=src, utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    json.dump(out, open(dst, 'w', encoding='utf-8'), indent=1)
    if not out['ok']:
        raise SystemExit(f'only {out["expected_steps"]} steps would fit')
    print(out['steps'], out['soft_s'])


if __name__ == '__main__':
    main(sys.argv[1:])
