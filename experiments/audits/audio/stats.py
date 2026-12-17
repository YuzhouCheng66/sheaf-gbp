"""Paired summaries conditional on speakers. Resample clips within speaker."""
import numpy as np, csv
from pathlib import Path as P
p=P('audio/follow')
def go():
    with (p/'perclip.csv').open() as f: rows=list(csv.DictReader(f))
    attrs=['pass','osc','ms','calls','slots','bytes','waves']
    data={};clips={}
    for r in rows:
        k=(r['env'],r['fault'],r['policy'])
        x=data.setdefault(k,np.full((300,len(attrs)),np.nan))
        i=int(r['i']);assert np.isnan(x[i,0])
        x[i]=[float(r[c]) for c in attrs]
        clips[i]=r['clip'].split('_')[1]
    assert len(data)==3*4*14 and all(np.isfinite(v).all() for v in data.values())
    g=np.random.default_rng(93652)
    ids=np.array([clips[i] for i in range(300)])
    inds=np.hstack([g.choice(np.where(ids==sp)[0],size=(5000,50)) for sp in sorted(set(ids))])
    w=np.array([np.bincount(v,minlength=300) for v in inds])/300
    with (p/'stats.csv').open('w') as f:
        o=csv.writer(f);o.writerow(['env','fault','policy']+attrs+['med','p95']+[k+a for k in ['win','err','ms','bytes'] for a in ['diff','lo','hi']])
        for k,v in sorted(data.items()):
            delta=data[k[:2]+('target',)]-v
            ci=np.quantile(w@delta,[.025,.975],axis=0)
            o.writerow(list(k)+v.mean(0).tolist()+np.quantile(v[:,2],[.5,.95]).tolist()+np.vstack([delta.mean(0),ci]).T[[0,1,2,5]].ravel().tolist())
            if k[0]!='stress' and k[1] in ('0','3','12','joint') and k[2] in ('target','adaptive','gbp','three_trim','anchor_pair','midpoint','extra_gbp','trigger2','three_gbp','den4','untargeted'):
                print('%-11s %5s %-12s %.3f %.3f %.3f %.2f %s'%(*k,*v.mean(0)[[0,1,2,5]],np.round(ci[:,0]*100,1)))
if __name__=='__main__':go()
