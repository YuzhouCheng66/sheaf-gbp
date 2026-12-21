"""Post-hoc singular-energy diagnostic. Run after run.py. Does not modify run.py outputs.

MSE and objective differences are common minus directed. Penalty 0.1 matches
the training checks in run.py. The same value is used across every task and
all folds, without consulting the validation scores for the main diagnostic.
"""
import sys
sys.dont_write_bytecode = True
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import run

HERE = Path(__file__).resolve().parent
LAM = 0.1
SEED = 17491

def pearson(x, y):
    left = x - np.mean(x, axis=-1, keepdims=True)
    right = y - np.mean(y, axis=-1, keepdims=True)
    return np.sum(left*right,axis=-1) / np.sqrt(
        np.sum(left**2, axis=-1) * np.sum(right**2,axis=-1))

def gain_energy(t, b):
    return np.sum(np.linalg.svd(t, compute_uv=False)[:b]**2)

def matrices(fits, kind, b):
    return np.column_stack([l @ r for l, r in fits[(kind,b)].values()])

def moments(x, y, c, e):
    pred_c, pred_e = x@c, x@e
    align = 2*np.sum(y*(pred_e-pred_c), axis=1)/5
    magnitude = np.sum(pred_e**2 - pred_c**2, axis=1)/5
    observed = np.sum((y-pred_c)**2-(y-pred_e)**2,axis=1)/5
    np.testing.assert_allclose(observed, align-magnitude, atol=1e-11, rtol=1e-11)
    return observed, [float(v.mean()) for v in [align, magnitude, observed]]

def evaluate(views, name, fold, selections, reference):
    x = views[name]
    blocks, weights, offset = {}, [], 0
    for k,q in views.items():
        if k == name:
            continue
        blocks[k] = slice(offset,offset+q.shape[1])
        offset += q.shape[1]
        weights.append(q/np.sqrt(q.shape[1]))
    y = np.column_stack(weights)
    xtr, ytr, xt, yt = x[:1200], y[:1200], x[1600:], y[1600:]
    n = len(xtr)
    gram = xtr.T @ xtr/n
    cross = xtr.T @ ytr/n
    d,v = np.linalg.eigh(gram)
    v = v[:, ::-1]
    d = np.maximum(d[::-1], 0.)
    def get_fit(lam):
        return run.fit_choices(blocks, lam, d, v, v.T @ cross)
    fits = get_fit(LAM)
    t = np.linalg.solve(np.linalg.cholesky(gram + LAM*np.eye(len(d))), cross)
    out = []
    losses = []
    for b in run.RANKS:
        c,e,a = [matrices(fits,kind,b) for kind in ('common','edge','broadcast')]
        energy = (sum(gain_energy(t[:,sl], b) for sl in blocks.values())-gain_energy(t,b))/5
        def objective(w):
            return (np.sum((ytr-xtr@w)**2)/n + LAM*np.sum(w*w))/5
        jc, je, ja = [objective(w) for w in (c,e,a)]
        np.testing.assert_allclose(energy,jc-je,atol=1e-11,rtol=1e-11)
        assert jc + 1e-11 >= je and je + 1e-11 >= ja
        diffs, test_moments = moments(xt,yt,c,e)
        _, train_moments = moments(xtr,ytr,c,e)
        losses.append(diffs)
        out.append(dict(source=name,b=b,training_energy_gap=float(energy),
                        training_mse_gap=train_moments[2], test_mse_gap=test_moments[2],
                        energy_check_error=float(abs(energy-jc+je)),
                        training_directed_minus_broadcast=float(je-ja),
                        train_alignment=train_moments[0],train_power=train_moments[1],
                        test_alignment=test_moments[0],test_power=test_moments[1]))
    # Separately account for the original validation-selected rank-1 results.
    c,e = [matrices(get_fit(selections[fold,name,kind]),kind,1) for kind in ('common','edge')]
    _, tuned_test = moments(xt,yt,c,e)
    _, tuned_train = moments(xtr,ytr,c,e)
    np.testing.assert_allclose(tuned_test[2],reference[f'fold{fold}']['1']['source_delta'][name],
                               atol=1e-10,rtol=1e-10)
    return out, np.stack(losses,axis=1), np.array([tuned_train,tuned_test])

def correlations(g,h):
    def residual(x):
        a=x.reshape(6,5)
        return (a-a.mean(0)-a.mean(1,keepdims=True)+a.mean()).ravel()
    return dict(pearson=float(pearson(g,h)),
                after_source_and_rank_centering=float(pearson(residual(g),residual(h))),
                no_saturated_caps=float(pearson(g.reshape(6,5)[:,:3].ravel(),h.reshape(6,5)[:,:3].ravel())),
                leave_source_out={v:float(pearson(a,b)) for i,v in enumerate(run.FILES)
                    for a,b in [(np.delete(g.reshape(6,5),i,axis=0).ravel(),
                                 np.delete(h.reshape(6,5),i,axis=0).ravel())]},
                leave_rank_out={v:float(pearson(a,b)) for i,v in enumerate(run.RANKS)
                    for a,b in [(np.delete(g.reshape(6,5),i,axis=1).ravel(),
                                 np.delete(h.reshape(6,5),i,axis=1).ravel())]})

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--archive',type=Path)
    parser.add_argument('--out',type=Path,default=HERE)
    args = parser.parse_args()
    raw = run.data(args.archive)
    with (HERE/'sources.csv').open() as f:
        selections={(int(r['fold']),r['source'],r['model']):float(r['lambda'])
                    for r in csv.DictReader(f) if r['b']=='1'}
    reference = json.loads((HERE/'scores.json').read_text())
    results=dict(fixed_lambda=LAM,bootstrap_seed=SEED,bootstrap_draws=5000,
        paired_bootstrap='stratified by digit, same images across all 30 cells, fixed training data',
        sign='positive common minus directed favors directed',
        moments='For each fold rows train,test. Columns twice alignment difference, power difference, MSE gap',
        source_order=list(run.FILES),rank_order=list(run.RANKS))
    tuned, shift_g, shift_h = [],[],[]
    for fold in range(6):
        split=run.split(fold)
        views={k:run.standardize(m,*split) for k,m in raw.items()}
        rows, gaps, tuned_src = [],[],[]
        for name in run.FILES:
            table,diffs,chosen = evaluate(views,name,fold,selections,reference)
            rows.extend(table)
            gaps.append(diffs)
            tuned_src.append(chosen)
        gap_mat = np.column_stack(gaps)
        g=np.array([r['training_energy_gap'] for r in rows])
        h=gap_mat.mean(axis=0)
        tuned.append(np.mean(tuned_src,axis=0))
        summary=correlations(g,h)
        if fold==0:
            # Retain the joint dependency of all cells in every replicate.
            rng=np.random.default_rng(SEED)
            idx=np.concatenate([40*i+rng.integers(40,size=(5000,40)) for i in range(10)],axis=1)
            draws=np.concatenate([pearson(g,gap_mat[batch].mean(1)) for batch in np.array_split(idx,50)])
            summary['paired_percentiles_95']=np.quantile(draws,[.025,.975]).tolist()
        else:
            shift_g.append(g);shift_h.append(h)
        summary['cells']=rows
        summary['tuned_rank1']=tuned[-1].tolist()
        results[f'fold{fold}']=summary
    results['pooled_shift']=correlations(np.mean(shift_g,0),np.mean(shift_h,0))
    results['pooled_shift']['tuned_rank1']=np.mean(tuned[1:],axis=0).tolist()
    results['pooled_shift']['fixed_rank1_training_gap']=float(np.mean(np.array(shift_g)[:,::5]))
    results['pooled_shift']['fixed_rank1_test_gap']=float(np.mean(np.array(shift_h)[:,::5]))
    args.out.mkdir(parents=True,exist_ok=True)
    (args.out/'diagnostic.json').write_text(json.dumps(results,indent=2)+'\n')
    print('Wrote fixed-penalty diagnostic and tuned rank-one decompositions.')

if __name__=='__main__':
    main()
