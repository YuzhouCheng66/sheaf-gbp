"""ssh_checks.py fit  <scripts dir> <ext run dir> <fit run dir> [--out x.json]
ssh_checks.py eval <ext run dir> <fit run dir> <eval run dir> [--out x.json]

Checks after the SSH jobs (D8-98 appendix 31), written 2026-12-03 before any formal SSH run, for the findings of the independent review
(review_ssh.md) that the pinned l8_ssh.py does not enforce itself. CPU only, no model; nothing here fits or selects anything.
  fit   1. slots without sentence spans count as not exact for every offline rule, but the real `s2t/g` rule would be silent (= exact) on
           a non-holder slot whose log p(none) is above tau. k = the number of such dev slots; the corrected margin is
           margin - 100 k / n_dev_slots. The launch gate is read on the corrected margin.
        2. the linear head: the largest absolute gradient of the fitted objective at the saved (w, b) on the fit rows (only when the
           saved head is the linear one).
        3. tau of the offline `top2g` rule (fitted on the extraction machine) next to the dev numbers.
  eval  the extraction and the evaluation used the same checkpoints, model, pointer layer and context; the dev readout recomputed on
        the evaluation GPU against the fit's, field by field (the run itself compares only exact_all)."""
import json
import os
import sys

import numpy as np


def jload(p):
    return json.load(open(p, encoding='utf-8'))


def check_fit(scripts, ext, fit):
    sys.path.insert(0, scripts)
    import l8_ssh as SS
    meta, fs = jload(os.path.join(ext, 'summary.json')), jload(os.path.join(fit, 'summary.json'))
    if meta.get('job') != 'ssh-ext' or fs.get('job') != 'ssh-fit' or int(meta['seed']) != int(fs['seed']) or fs['feats']['sha256'] != meta['feats']['sha256']:
        raise SystemExit('the fit does not belong to the ext run')
    head, theta, _L, _H = SS.load_head(os.path.join(fit, 'head.npz'))
    slots = SS.unpack(SS.load_npz(os.path.join(ext, 'feats.npz')))
    fit_r, dev_r = SS.split_rows(len(meta['ids']), int(fs['fit_n']), int(fs['dev_n']))
    dev_s, fit_s = [s for s in slots if s['q'] in dev_r], [s for s in slots if s['q'] in fit_r]
    tau = float(fs['tau'])
    k = sum(1 for s in dev_s if not s['ok'] and not s['informed'] and s['none_logp'] > tau)
    margin = float(fs['margin_exact_over_top2g'])
    corrected = margin - 100.0 * k / len(dev_s)
    out = dict(seed=int(fs['seed']), kind=fs['kind'], theta=fs['theta'], tau=tau, ext_gate_fit=meta.get('gate_fit'), dev_slots=len(dev_s), no_spans=dict(dev=sum(1 for s in dev_s if not s['ok']), fit=sum(1 for s in fit_s if not s['ok'])),
               incomplete=dict(dev=sum(1 for s in dev_s if s['ok'] and not s['complete']), fit=sum(1 for s in fit_s if s['ok'] and not s['complete'])),
               shortened=dict(dev=sum(1 for s in dev_s if s['shortened']), fit=sum(1 for s in fit_s if s['shortened'])), nospan_uninformed_gated_dev=k, margin=margin, margin_corrected=corrected,
               gate_margin=float(fs['consts']['gate_margin']), launch_gate=bool(fs['launch_gate']), launch_gate_corrected=bool(corrected >= float(fs['consts']['gate_margin'])), lin_grad=None)
    if head['kind'] == 'lin':
        X, y = SS.stack_xy(fit_s)
        Z = (X - head['mu']) / head['sd']
        p = 1.0 / (1.0 + np.exp(-(Z @ head['w'] + head['b'])))
        r = p - y.astype(np.float64)
        l2 = float(fs['consts']['l2'])
        gw = Z.T @ r / len(y) + (l2 / len(y)) * head['w']
        out['lin_grad'] = dict(max_abs=float(max(np.abs(gw).max(), abs(r.mean()))), w_norm=float(np.linalg.norm(head['w'])), n=int(len(y)), features=int(X.shape[1]),
                               constant_features=int((X.std(0) < 1e-6).sum()))
    return out


def check_eval(ext, fit, ev):
    meta, fs, s = jload(os.path.join(ext, 'summary.json')), jload(os.path.join(fit, 'summary.json')), jload(os.path.join(ev, 'summary.json'))
    if meta.get('job') != 'ssh-ext' or fs.get('job') != 'ssh-fit' or s.get('job') != 'ssh':
        raise SystemExit('not an ext / fit / eval triple')
    same = dict(seed=(int(meta['seed']), int(fs['seed']), int(s['seed'])), feats_sha=(meta['feats']['sha256'], fs['feats']['sha256']), head_sha=(fs['head']['sha256'], s['head']['sha256']),
                tsend_sha=(meta['tsend']['sha256'], s['tsend']['sha256']), b0_sha=((meta.get('b0') or {}).get('sha256'), (s.get('b0') or {}).get('sha256')), model=(meta['model'], s['model']),
                ptr_layer=(int(meta['ptr_layer']), int(s['config']['ptr_layer'])), max_ctx_tokens=(meta['config'].get('max_ctx_tokens'), s['config'].get('max_ctx_tokens')),
                l8_ssh=(meta['scripts_sha']['l8_ssh.py'], s['scripts_sha']['l8_ssh.py']), heads_sha=(meta['data']['heads'].get('sha256'), s['data']['heads'].get('sha256')))
    bad = sorted(k for k, v in same.items() if len(set(v)) != 1)
    here, there = s['dev_check']['readout'], fs['dev']['ssh']
    diffs = {k: (here[k] - there[k]) for k in sorted(there) if isinstance(there[k], (int, float)) and not isinstance(there[k], bool) and isinstance(here.get(k), (int, float))}
    hist = {k: (here.get(k), there.get(k)) for k in there if isinstance(there[k], dict)}
    return dict(seed=int(s['seed']), same=same, mismatched=bad, ok=not bad, dev_check={k: s['dev_check'][k] for k in ('exact_here', 'exact_fit', 'diff', 'ok', 'gpu', 'fit_gpu')}, dev_readout_diff=diffs, dev_hist=hist,
                launch_gate=bool(fs['launch_gate']))


def main(argv):
    out = None
    if '--out' in argv:
        k = argv.index('--out')
        out = argv[k + 1]
        argv = argv[:k] + argv[k + 2:]
    if len(argv) != 4 or argv[0] not in ('fit', 'eval'):
        raise SystemExit(__doc__)
    res = check_fit(*argv[1:]) if argv[0] == 'fit' else check_eval(*argv[1:])
    print(json.dumps(res, indent=1, ensure_ascii=False))
    if out:
        json.dump(res, open(out, 'w'), indent=1)
    return res


if __name__ == '__main__':
    main(sys.argv[1:])
