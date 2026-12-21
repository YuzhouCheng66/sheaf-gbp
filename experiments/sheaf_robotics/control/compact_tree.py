"""HPC follow-up, low-precision and low-rank conventional tree GBP.

Run from general/control with Python 3.10+, NumPy and CPU PyTorch.
No downloaded models, GPU, MPI or existing pilot recomputation are needed.
"""
import json
from dataclasses import replace, asdict
import numpy as np
import control
from control import ROOT, Policy, Panel, setup, rollout
from team import tree_plan,tables
from summarize import stats,paired
from tune import evaluate,score

SAVED_BUILD=control.build
SAVED_COMMUNICATE=control.communicate
FROZEN=json.loads((ROOT/'frozen.json').read_text())
BASE=Policy(**FROZEN['policies']['couple'])
SEEDS=(49156319,49157381)
BATCH=128
OUT=ROOT/'compact'


def axes(mapping,cov):
    """PCA of the precomputed partial posterior contribution."""
    Q=mapping@cov@mapping.T
    lam,V=np.linalg.eigh((Q+Q.T)*0.5)
    keep=lam>lam.max()*1.e-12
    assert np.any(keep)
    return V[:,keep],np.sqrt(lam[keep])


def build_compact(panel,spec):
    if spec.mode!='compressed_tree':
        return SAVED_BUILD(panel,spec)
    cfg,_,nb,A,L,_,_,sd=setup(panel)
    G,_,cov,_,_=tables(panel,spec,cfg,A,sd)
    arcs,depth=tree_plan(nb)
    n=panel.n
    support=[[2*i,2*i+1] for i in range(n)]
    records=[]
    for child,parent in reversed(arcs):
        ind=np.asarray(support[child],dtype=int)
        basis=axes(G[:,ind],cov[np.ix_(ind,ind)])
        records.append((child,parent,basis))
        support[parent].extend(support[child])
    assert sorted(support[0])==list(range(2*n))
    final=axes(G,cov)
    widths=[len(basis[1]) for _,_,basis in records]+[len(final[1])]*(n-1)
    edges=[(j,i) for j,i,_ in records]+[(j,i) for i,j in arcs]
    assert all(i in nb[j] for j,i in edges)
    # rollout uses the length of the encoded array and edge list to charge
    # the exact total scheduled wire dimension and directed packet count.
    return (None,range(sum(widths)),None,None,edges,widths,
            (G,L,records,arcs,final,depth))


def quantized(values,basis,spec):
    U,prior_sd=basis
    z=values@U
    if spec.bits==32:
        return z.astype(np.float32).astype(float)@U.T
    scale=prior_sd*spec.spread
    v=z/scale
    if spec.coding=='gaussian':
        assert spec.bits==2
        q=np.where(v>=0.,1.,-1.)*np.where(np.abs(v)<.98159883,.45278004,1.51041761)
    elif spec.coding=='tread':
        half=2**(spec.bits-1)-1
        q=np.rint(np.clip(v,-1.,1.)*half)/half
    else:
        raise ValueError(spec.coding)
    return (q*scale)@U.T


def run_messages(y,model,spec):
    if spec.mode!='compressed_tree':
        return SAVED_COMMUNICATE(y,model,spec)
    G,L,records,arcs,final,_=model[-1]
    n=len(arcs)+1
    blocks=[y[:,2*j:2*j+2]@G[:,2*j:2*j+2].T for j in range(n)]
    for j,i,basis in records:
        blocks[i]+=quantized(blocks[j],basis,spec)
    # Send each root packet without recompression on all child links.
    decoded=quantized(blocks[0],final,spec)
    for j,i in arcs:
        blocks[j]=decoded if i==0 else blocks[i]
    return np.hstack([w@L[2*j:2*j+2].T for j,w in enumerate(blocks)])


def candidates(b):
    scales=(.0625,.125,.25,.375,.5,.75,1.,1.5,2.,3.,4.)
    for coding in (['gaussian','tread'] if b==2 else ['tread']):
        for a in scales:
            yield replace(BASE,mode='compressed_tree',bits=b,coding=coding,spread=a)


def main():
    OUT.mkdir(exist_ok=True)
    # Reuse the pinned rollout literally. Only its two local action callbacks
    # are replaced, and only the newly named tree mode changes behavior.
    control.build=build_compact
    control.communicate=run_messages
    specs={'single8':BASE,
           'single4same':replace(BASE,bits=4),
           'single4tuned':Policy(**FROZEN['policies']['couple4']),
           'tree32':replace(BASE,mode='tree',bits=32),
           'pc32':replace(BASE,mode='compressed_tree',bits=32)}
    tuning={}
    for b in (2,4,8):
        tuning[str(b)]=[evaluate(s) for s in candidates(b)]
        chosen=max(tuning[str(b)],key=score)
        specs['pc'+str(b)]=Policy(**chosen['spec'])
        print('pilot',b,chosen,flush=True)
    meta=dict(tuning=tuning,policies={k:asdict(s) for k,s in specs.items()},
              seeds=SEEDS,batch=BATCH,panel_stride=2063,
              numpy=np.__version__,torch=str(control.torch.__version__))
    (OUT/'plan.json').write_text(json.dumps(meta,indent=2)+'\n')
    raw={}
    per_panel={}
    traffic={}
    for i,params in enumerate(FROZEN['panels']):
        p=Panel(**params)
        name=p.name
        y=np.random.default_rng(96761+i).normal(size=(64,2*p.n))
        tree=build_compact(p,specs['pc32'])
        G,L,records,arcs,final,depth=tree[-1]
        # Check the effect of float32 transmission on a full linear basis.
        W=run_messages(y,tree,specs['pc32'])
        assert np.max(np.abs(W-y@G.T@L.T))<2.e-5
        traffic[name]=dict(sent_coordinates=len(tree[1]),n_packets=len(tree[4]),
                           rounds=2*depth,widths=tree[5])
        group={}
        for label,spec in specs.items():
            values=np.vstack([rollout(p,spec,seed+i*2063,BATCH) for seed in SEEDS])
            if label.startswith('pc'):
                assert np.all(values[:,6]==values[:,0]*spec.bits*len(tree[1]))
            raw[name+'__'+label]=values
            group[label]=values
        per_panel[name]=group
        print(name,{k:int(v[:,2].sum()) for k,v in group.items()},flush=True)
    np.savez_compressed(OUT/'episodes.npz',**raw)
    summaries={p:{k:stats(v) for k,v in group.items()} for p,group in per_panel.items()}
    summaries['pooled']={k:stats(np.vstack([g[k] for g in per_panel.values()])) for k in specs}
    contrasts={}
    for source in ['single8','single4same']:
        for control_name in ['tree32','pc32','pc2','pc4','pc8']:
            diff={k:g[source][:,2]-g[control_name][:,2] for k,g in per_panel.items()}
            contrasts[source+'__'+control_name]={k:paired([v]) for k,v in diff.items()}
            contrasts[source+'__'+control_name]['pooled']=paired(list(diff.values()))
    (OUT/'summary.json').write_text(json.dumps(dict(stats=summaries,paired=contrasts,
           traffic=traffic),indent=2)+'\n')
    print('main bits', {k:v['mean_bits_per_tick'] for k,v in summaries['main'].items()})
    print('pooled', {k:v['successes'] for k,v in summaries['pooled'].items()})


if __name__=='__main__':
    try:
        main()
    finally:
        control.build=SAVED_BUILD
        control.communicate=SAVED_COMMUNICATE
