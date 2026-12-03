#!/usr/bin/env python
"""omsg_plan.py (Claude, 2026-12-03, D8-98 appendix 11): pick the number of training steps of the OMSG arms from the timing lease of the
launch machine, by the rule written down before any formal result (appendix 10: 1,250 steps, or 1,000 for BOTH arms when 1,250 steps
of the arm wi take more than 4,300 s; appendix 11 adds: the final evaluation must fit the lease).

usage: omsg_plan.py <timing run dir> <cap seconds> <record.json> [n_val n_fresh pre_n]   -> prints "<steps> <soft stop seconds>"
Reads only <dir>/log.txt (training step times) and <dir>/summary.json (evaluation seconds per question). Standard library only.
"""
import json
import math
import os
import re
import sys
import time

RULE_STEPS, RULE_FALLBACK, RULE_SECONDS = 1250, 1000, 4300.0
SAFETY, SLACK_S, MIN_STEPS = 1.15, 120.0, 500


def step_time(log_text):
    """mean seconds per step over the log lines after the first one (the first 10 steps hold the warm-up of the GPU kernels)"""
    rows = [(int(a), float(c)) for a, _b, c in re.findall(r' step (\d+)/(\d+) loss .*? ([0-9.]+) s/step', log_text)]
    if len(rows) < 2:
        raise ValueError(f'need at least two step lines in the log, found {len(rows)}')
    later = [t for _s, t in rows[1:]]
    return sum(later) / len(later), rows


def plan(t, e, load_s, cap, n_val=1000, n_fresh=1000, pre_n=200):
    """t: s/step of the arm wi; e: evaluation seconds per question of the arm wi (all receivers, windows and states included).
    the arm wi evaluates VAL three times (injection, shuf, none) and fresh once, and reads pre_n questions twice before training."""
    hard = cap - 60.0                                                          # the deadline the launcher hands to the runner
    final_eval = SAFETY * e * (3 * n_val + n_fresh) + SLACK_S
    before = load_s + SAFETY * e * 2 * pre_n + 30.0
    soft = hard - final_eval                                                   # seconds after the lease start at which training must stop
    room = soft - before                                                       # seconds left for training
    if RULE_STEPS * t <= RULE_SECONDS and RULE_STEPS * t <= room:
        steps, why = RULE_STEPS, 'appendix 10: 1,250 steps take no more than 4,300 s'
    elif RULE_FALLBACK * t <= room:
        steps = RULE_FALLBACK
        why = 'appendix 10: 1,250 steps exceed 4,300 s' if RULE_STEPS * t > RULE_SECONDS else 'appendix 11: 1,250 steps and the final evaluation do not fit the lease'
    else:
        steps, why = int(50 * math.floor(room / t / 50.0)), 'appendix 11 (DEVIATION): 1,000 steps and the final evaluation do not fit the lease'
    return dict(steps=steps, soft_s=int(soft), reason=why, ok=bool(steps >= MIN_STEPS), room_s=room, final_eval_s=final_eval, before_s=before,
                train_s_planned=steps * t, hard_s=hard)


def main(argv):
    d, cap, rec = argv[0], float(argv[1]), argv[2]
    n_val, n_fresh, pre_n = (int(x) for x in argv[3:6]) if len(argv) >= 6 else (1000, 1000, 200)
    if os.path.exists(rec):
        raise SystemExit(f'{rec} exists (never overwrite)')
    s = json.load(open(os.path.join(d, 'summary.json'), encoding='utf-8'))
    if s.get('job') != 'omsg' or s.get('msg') != 'wi':
        raise SystemExit('the timing run must be the arm wi of l8_msg.py')
    t, rows = step_time(open(os.path.join(d, 'log.txt'), encoding='utf-8').read())
    es = dict(val=s['val']['timing']['total_s_per_example'], fresh=s['fresh']['timing']['total_s_per_example'],
              shuf=s['controls']['shuf']['timing']['total_s_per_example'], none=s['controls']['none']['timing']['total_s_per_example'])
    e = max(es['val'], es['fresh'], es['shuf'])
    p = plan(t, e, float(s['timings']['load_s']), cap, n_val, n_fresh, pre_n)
    p.update(step_time_s=t, step_lines=rows, eval_s_per_question=e, eval_s_by_set=es, load_s=s['timings']['load_s'], cap_s=cap, timing_run=d, n_val=n_val, n_fresh=n_fresh,
             pre_n=pre_n, host=s.get('host'), gpu=s.get('config', {}).get('gpu'), scripts_sha=s.get('scripts_sha'), utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    with open(rec, 'w', encoding='utf-8') as f:
        json.dump(p, f, indent=1)
    if not p['ok']:
        raise SystemExit(f'only {p["steps"]} steps fit: not launched')
    print(p['steps'], p['soft_s'])


if __name__ == '__main__':
    main(sys.argv[1:])
