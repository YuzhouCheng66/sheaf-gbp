#!/usr/bin/env python
"""L9 stage 0 (groundwork for D8-99): CPU-only diagnostic on the saved D8-97 belief-arm predictions. Not a pre-registered arm.

Measures the structure of the selection problem that a factor graph over text answers would have to solve:
  pool sizes and ceilings, within-question discrimination, dependence between the agents' verifier scores (effective votes),
  and how much any re-fusion of the EXISTING per-agent, per-candidate scores can gain (fixed rules and cross-fitted learned rules).
Input: runs/l7/VER-N{N}-s{seed}/preds_{val,fresh}.json (written by l7_nagents.py --keep-preds)."""
import argparse
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import l1_data as DATA  # noqa: E402

em = lambda a, b: float(DATA.exact_match(a, b))
norm = getattr(DATA, 'normalize_answer')


def load(runs, n, seed, split):
    p = os.path.join(runs, f'VER-N{n}-s{seed}', f'preds_{split}.json')
    rows = json.load(open(p, encoding='utf-8'))
    out = []
    for r in rows:
        C = r['union']
        if not C:
            continue
        S = np.asarray(r['ver_scores'], dtype=np.float64)          # [N, K]
        lab = np.asarray([em(c, r['gold']) for c in C])
        idx = {norm(c): k for k, c in enumerate(C)}
        tops = [idx[norm(cl[0])] if cl else 0 for cl in r['cands']]
        sup = np.zeros(len(C))
        for t in tops:
            sup[t] += 1
        pp = np.zeros(len(C)); cnt = np.zeros(len(C))
        for i, t in enumerate(tops):
            pp[t] += float(r['p'][i]); cnt[t] += 1
        out.append(dict(id=r['id'], S=S, S0=np.asarray(r['prior_scores'], dtype=np.float64), lab=lab, inf=list(r['informed']), owner=r['owner'], tops=tops,
                        sup=sup, pmean=np.where(cnt > 0, pp / np.maximum(cnt, 1), 0.0), N=S.shape[0], K=S.shape[1]))
    return out


def argmax_first(v):
    return int(np.argmax(v))                                         # numpy returns the first maximum, as in l7_nagents.argmax_first


# ------------------------------------------------------------------ fixed fusion rules: example -> score vector over the union
def r_sum(e): return e['S'].sum(0)
def r_max(e): return e['S'].max(0)
def r_median(e): return np.median(e['S'], 0)
def r_prior(e): return e['S'].sum(0) - (e['N'] - 1) * e['S0']
def r_meansig(e): return (1 / (1 + np.exp(-e['S']))).mean(0)
def r_signvote(e): return (e['S'] > 0).sum(0) + 1e-3 * e['S'].sum(0)
def r_support(e): return e['sup'] + 1e-3 * e['S'].sum(0)
def r_informed(e): return e['S'][e['inf']].sum(0)


def r_zsum(e):
    S = e['S']
    if e['K'] < 2:
        return S.sum(0)
    sd = S.std(1, keepdims=True)
    return np.where(sd > 1e-9, (S - S.mean(1, keepdims=True)) / np.maximum(sd, 1e-9), 0.0).sum(0)


def r_borda(e):
    S = e['S']; out = np.zeros(e['K'])
    for i in range(e['N']):
        for a in range(e['K']):
            out[a] += (S[i] < S[i, a]).sum() + 0.5 * ((S[i] == S[i, a]).sum() - 1)
    return out + 1e-6 * S.sum(0)


def r_copeland(e):
    S = e['S']; K = e['K']; out = np.zeros(K)
    for a in range(K):
        for b in range(K):
            if a != b:
                v = np.sign(S[:, a] - S[:, b]).sum()
                out[a] += 1.0 if v > 0 else (0.5 if v == 0 else 0.0)
    return out + 1e-6 * S.sum(0)


def r_minimax(e): return e['S'].min(0)


RULES = dict(sum=r_sum, max=r_max, min=r_minimax, median=r_median, prior=r_prior, meansig=r_meansig, signvote=r_signvote, support=r_support, zsum=r_zsum,
             borda=r_borda, copeland=r_copeland, oracle_informed=r_informed)


def acc(exs, rule):
    return np.asarray([e['lab'][argmax_first(rule(e))] for e in exs])


# ------------------------------------------------------------------ cross-fitted learned re-fusions of the existing scores
def feats(e):
    S = e['S']; s = S.sum(0); K = e['K']
    srt = np.sort(S, 0)                                              # per candidate, the agents' scores sorted ascending (permutation invariant)
    cols = [s / e['N'], S.max(0), S.min(0), S.std(0), e['S0'], e['sup'] / e['N'], e['pmean'], np.full(K, 1.0 / K),
            s / e['N'] - (s / e['N']).mean(), (s >= s.max() - 1e-12).astype(float)]
    cols += [srt[i] for i in range(S.shape[0])]
    return np.stack(cols, 1)                                         # [K, F]


def fit_pointwise(train):
    from sklearn.linear_model import LogisticRegression
    X = np.concatenate([feats(e) for e in train]); y = np.concatenate([e['lab'] for e in train])
    mu, sd = X.mean(0), X.std(0) + 1e-6
    clf = LogisticRegression(C=1.0, max_iter=2000).fit((X - mu) / sd, y)
    return lambda e: clf.decision_function((feats(e) - mu) / sd)


def fit_pairwise(train):
    """logistic regression on within-question feature differences (positive minus negative), no intercept: a learned ranking rule"""
    from sklearn.linear_model import LogisticRegression
    D = []
    for e in train:
        F = feats(e); pos = np.where(e['lab'] == 1)[0]; neg = np.where(e['lab'] == 0)[0]
        for a in pos:
            for b in neg:
                D.append(F[a] - F[b])
    if len(D) < 20:
        return None
    D = np.asarray(D); sd = D.std(0) + 1e-6
    X = np.concatenate([D, -D]) / sd; y = np.concatenate([np.ones(len(D)), np.zeros(len(D))])
    clf = LogisticRegression(C=1.0, max_iter=2000, fit_intercept=False).fit(X, y)
    w = clf.coef_[0] / sd
    return lambda e: feats(e) @ w


def fit_gauss_llr(train):
    """class-conditional Gaussians of a single score (pooled over agents); fused score = sum of per-agent log-likelihood ratios"""
    s1 = np.concatenate([e['S'][:, e['lab'] == 1].ravel() for e in train]); s0 = np.concatenate([e['S'][:, e['lab'] == 0].ravel() for e in train])
    m1, v1, m0, v0 = s1.mean(), s1.var() + 1e-6, s0.mean(), s0.var() + 1e-6
    def rule(e):
        S = e['S']
        return (-(S - m1) ** 2 / (2 * v1) - 0.5 * math.log(v1) + (S - m0) ** 2 / (2 * v0) + 0.5 * math.log(v0)).sum(0)
    return rule, dict(m1=float(m1), sd1=float(v1 ** .5), m0=float(m0), sd0=float(v0 ** .5))


# ------------------------------------------------------------------ discrimination and dependence
def pair_stats(exs):
    """questions whose union holds both a correct and a wrong candidate (the only ones where selection matters)"""
    dec = [e for e in exs if e['lab'].max() == 1 and e['lab'].min() == 0]
    d_rows, roles, pa_sum = [], [], []
    for e in dec:
        pos = np.where(e['lab'] == 1)[0]; neg = np.where(e['lab'] == 0)[0]
        for a in pos:
            for b in neg:
                d = e['S'][:, a] - e['S'][:, b]
                d_rows.append(d); roles.append([1 if i in e['inf'] else 0 for i in range(e['N'])])
                t = d.sum(); pa_sum.append(1.0 if t > 0 else (0.5 if t == 0 else 0.0))
    if not d_rows:
        return None
    Dm = np.asarray(d_rows); R = np.asarray(roles)
    N = Dm.shape[1]
    pa_agent = np.where(Dm > 0, 1.0, np.where(Dm == 0, 0.5, 0.0))
    out = dict(n_questions=len(exs), n_decidable=len(dec), n_pairs=len(Dm), pair_acc_sum=float(np.mean(pa_sum)),
               pair_acc_agent_informed=float(pa_agent[R == 1].mean()) if (R == 1).any() else None,
               pair_acc_agent_ignorant=float(pa_agent[R == 0].mean()) if (R == 0).any() else None,
               d_mean_informed=float(Dm[R == 1].mean()) if (R == 1).any() else None, d_sd_informed=float(Dm[R == 1].std()) if (R == 1).any() else None,
               d_mean_ignorant=float(Dm[R == 0].mean()) if (R == 0).any() else None, d_sd_ignorant=float(Dm[R == 0].std()) if (R == 0).any() else None)
    # dependence of the agents' score differences. Agents are exchangeable by index, so sort each row by role (informed first) before correlating.
    order = np.argsort(-R, 1, kind='stable'); Ds = np.take_along_axis(Dm, order, 1); Rs = np.take_along_axis(R, order, 1)
    Cm = np.corrcoef(Ds.T)
    off = Cm[~np.eye(N, dtype=bool)]
    rho = float(np.nanmean(off)); out['rho_d_mean'] = rho; out['n_eff_kish'] = float(N / (1 + (N - 1) * rho))
    ev = np.linalg.eigvalsh(np.nan_to_num(Cm)); out['n_eff_lambda'] = float(N / ev.max())
    if N == 4 and (Rs[:, :2] == 1).all() and (Rs[:, 2:] == 0).all():
        out['rho_inf_inf'] = float(Cm[0, 1]); out['rho_ign_ign'] = float(Cm[2, 3]); out['rho_inf_ign'] = float(np.mean([Cm[0, 2], Cm[0, 3], Cm[1, 2], Cm[1, 3]]))
    out['sign_agree'] = float(np.mean([(np.sign(Dm[:, i]) == np.sign(Dm[:, j])).mean() for i in range(N) for j in range(i + 1, N)]))
    # the best linear rule that knows the roles (oracle): Fisher weights from the role-sorted differences
    mu = Ds.mean(0); Sg = np.cov(Ds.T) + 1e-6 * np.eye(N)
    w = np.linalg.solve(Sg, mu); t = Ds @ w
    out['pair_acc_fisher_oracle_roles_insample'] = float(np.mean(np.where(t > 0, 1.0, np.where(t == 0, 0.5, 0.0))))
    out['fisher_w_role_sorted'] = [float(x) for x in w / (np.abs(w).sum() + 1e-12)]
    out['dprime_sum'] = float(Dm.sum(1).mean() / (Dm.sum(1).std() + 1e-9))
    return out


def class_corr(exs):
    out = {}
    for y in (1, 0):
        rows = [e['S'][:, k] for e in exs for k in range(e['K']) if e['lab'][k] == y]
        if len(rows) < 30:
            continue
        A = np.asarray(rows); N = A.shape[1]; Cm = np.corrcoef(A.T); rho = float(np.nanmean(Cm[~np.eye(N, dtype=bool)]))
        out['correct' if y else 'wrong'] = dict(n=len(rows), rho=rho, n_eff=float(N / (1 + (N - 1) * rho)), mean=float(A.mean()), sd=float(A.std()))
    return out


def pool_table(exs):
    tab = {}
    for e in exs:
        t = tab.setdefault(min(e['K'], 4), dict(n=0, any=0.0, sum_ok=0.0))
        t['n'] += 1; t['any'] += e['lab'].max(); t['sum_ok'] += e['lab'][argmax_first(r_sum(e))]
    return {str(k) + ('+' if k == 4 else ''): dict(n=v['n'], share=round(v['n'] / len(exs), 3), any_correct=round(100 * v['any'] / v['n'], 1), sum_em=round(100 * v['sum_ok'] / v['n'], 1),
                                                    cond_sel=(round(v['sum_ok'] / v['any'], 3) if v['any'] else None)) for k, v in sorted(tab.items())}


def support_table(exs):
    tab = {}
    for e in exs:
        for k in range(e['K']):
            t = tab.setdefault(int(e['sup'][k]), [0, 0.0]); t[0] += 1; t[1] += e['lab'][k]
    return {str(k): dict(n=v[0], p_correct=round(v[1] / v[0], 3)) for k, v in sorted(tab.items())}


def boot_diff(a, b, n_boot=2000, seed=0):
    rng = np.random.RandomState(seed); d = a - b; n = len(d)
    bs = np.asarray([d[rng.randint(0, n, n)].mean() for _ in range(n_boot)])
    return float(100 * d.mean()), float(100 * np.percentile(bs, 2.5)), float(100 * np.percentile(bs, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', default='runs/l7'); ap.add_argument('--out', default='runs/l9_stage0')
    ap.add_argument('--n-agents', default='2,4'); ap.add_argument('--seeds', default='342101,342202')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    res = {}
    for n in [int(x) for x in a.n_agents.split(',')]:
        for seed in a.seeds.split(','):
            data = {sp: load(a.runs, n, seed, sp) for sp in ('val', 'fresh')}
            key = f'N{n}-s{seed}'; res[key] = {}
            for sp, other in (('val', 'fresh'), ('fresh', 'val')):
                exs, tr = data[sp], data[other]
                r = dict(n=len(exs), any_correct=round(100 * float(np.mean([e['lab'].max() for e in exs])), 2), mean_K=round(float(np.mean([e['K'] for e in exs])), 3))
                base = acc(exs, r_sum)
                r['em'] = {k: round(100 * float(acc(exs, f).mean()), 2) for k, f in RULES.items()}
                learned = {}
                learned['stack_pointwise'] = fit_pointwise(tr)
                pw = fit_pairwise(tr)
                if pw is not None:
                    learned['stack_pairwise'] = pw
                g, gp = fit_gauss_llr(tr); learned['gauss_llr'] = g; r['gauss_params_fit_on_other_split'] = gp
                r['em_crossfit'] = {}; r['diff_vs_sum'] = {}
                for k, f in list(learned.items()) + [(k, RULES[k]) for k in ('max', 'zsum', 'copeland', 'oracle_informed')]:
                    v = acc(exs, f)
                    if k in learned:
                        r['em_crossfit'][k] = round(100 * float(v.mean()), 2)
                    r['diff_vs_sum'][k] = [round(x, 2) for x in boot_diff(v, base)]
                r['pool'] = pool_table(exs); r['support'] = support_table(exs); r['pairs'] = pair_stats(exs); r['class_corr'] = class_corr(exs)
                r['cond_sel_sum'] = round(float(base.sum() / max(1.0, sum(e['lab'].max() for e in exs))), 3)
                res[key][sp] = r
                ps = r['pairs'] or {}
                print(f"{key} {sp}: n {r['n']} any {r['any_correct']} K {r['mean_K']} | sum {r['em']['sum']} max {r['em']['max']} zsum {r['em']['zsum']} copeland {r['em']['copeland']} "
                      f"support {r['em']['support']} oracle_inf {r['em']['oracle_informed']} | crossfit {r['em_crossfit']} | cond_sel {r['cond_sel_sum']} | decidable {ps.get('n_decidable')} "
                      f"pair_acc sum {ps.get('pair_acc_sum') and round(ps['pair_acc_sum'], 3)} inf {ps.get('pair_acc_agent_informed') and round(ps['pair_acc_agent_informed'], 3)} "
                      f"ign {ps.get('pair_acc_agent_ignorant') and round(ps['pair_acc_agent_ignorant'], 3)} | rho_d {ps.get('rho_d_mean') and round(ps['rho_d_mean'], 3)} "
                      f"n_eff {ps.get('n_eff_kish') and round(ps['n_eff_kish'], 2)} / {ps.get('n_eff_lambda') and round(ps['n_eff_lambda'], 2)}", flush=True)
                print('    pool', r['pool']); print('    support', r['support']); print('    class_corr', {k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in r['class_corr'].items()})
                if ps:
                    print('    pairs', {k: (round(v, 3) if isinstance(v, float) else v) for k, v in ps.items() if k not in ('n_questions',)})
                print('    diff_vs_sum (points, 95% bootstrap)', r['diff_vs_sum'])
    json.dump(res, open(os.path.join(a.out, 'stage0.json'), 'w'), indent=1)
    print('written', os.path.join(a.out, 'stage0.json'))


if __name__ == '__main__':
    main()
