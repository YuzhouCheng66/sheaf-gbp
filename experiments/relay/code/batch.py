"""Offline expert audit. All masks, expert queries and disagreements are charged."""
import numpy as np
from scipy.stats import hypergeom
import csv,sys,json,time
from pathlib import Path
from features import pairs,U,V
from route import reference,write
P=Path('results')
N=2600; A=910; B=13; alpha=.05
def observations():
    reference('target')
    y=np.load(P/'target-labels.npz')['gold']
    expert=np.array([[int(r['u']),int(r['v'])] for r in csv.DictReader(open('private/paired-target.csv'))])
    data={}
    for name in ['full','doc','pair','gaussian','tilt','cold']:
        z=np.load(P/('target-'+(name if name in ['doc','pair'] else 'full')+'.npz'))['z']
        if name in ['gaussian','tilt','cold']:
            if name!='gaussian':
                z=np.exp((z-z.max(1,keepdims=True))/(1 if name=='tilt' else .1))
            z=np.array([np.bincount(U,w,10)+np.bincount(V,w,10) for w in z])
        idx=np.argsort(-z,kind='stable',axis=1)
        s=np.sort(z,axis=1)
        isnode=z.shape[1]==10
        pred=np.sort(idx[:,:2],axis=1) if isnode else pairs[idx[:,0]]
        m=s[:,-2]-s[:,-3] if isnode else s[:,-1]-s[:,-2]
        data[name+'_m']=m
        data[name+'_dis']=(pred!=expert).any(1)
        data[name+'_ok']=(pred==y).all(1)
    np.savez_compressed(P/'target-audit.npz',**data)
def run():
    expert=np.load(P/'target-expert.npz')['hits']==2
    zs=np.load(P/'target-audit.npz')
    ks=np.arange(1,min(N-B,A)+1)
    allowed=hypergeom.cdf(ks-1,N,A,B+ks)
    k=int(ks[allowed<=alpha][-1])
    bound=allowed[k-1]
    assert bound<=alpha<allowed[k]
    print('N a B k bound next',N,A,B,k,bound,allowed[k])
    g=np.random.default_rng(576003)
    masks=np.zeros((5000,N),bool)
    for row in masks:row[g.choice(N,A,replace=False)]=True
    records=[];rows=[]
    for name in ['full','doc','pair','gaussian','tilt','cold']:
        m,d,c=(zs[name+'_'+key] for key in ['m','dis','ok'])
        assert d.dtype==bool and np.isfinite(m).all() and not np.any((c!=expert)&~d)
        vals=[]
        for j,mask in enumerate(masks):
            sample=np.sort(m[mask&d])
            t=sample[-k] if len(sample)>=k else -np.inf
            skipped=(~mask)&(m>t)
            changed=(skipped&d).sum()
            gain=(skipped&c&~expert).sum();loss=(skipped&~c&expert).sum()
            n=skipped.sum()
            vals.append([n,changed,gain,loss])
            if j==0:
                for i in range(N):
                    rows.append(dict(i=i,policy=name,audited=int(mask[i]),skip=int(skipped[i]),changed=int(skipped[i]&d[i])))
                rec=dict(policy=name,N=N,a=A,B=B,k=k,bound=bound,next_bound=allowed[k],threshold=t,
                         skipped=n,calls=N-n,changed=changed,saved=gain,lost=loss,correct=expert.sum()+gain-loss,
                         local=c.sum(),expert=expert.sum(),disagreements=d.sum(),random_changed=n*d.mean(),
                         random_correct=expert.sum()+n*(c.mean()-expert.mean()))
        skips,changes,wins,losses=np.array(vals).T
        rec.update(draws=len(vals),mean_skips=skips.mean(),q025=np.quantile(skips,.025),q975=np.quantile(skips,.975),
                   mean_changed=changes.mean(),over_budget=int((changes>B).sum()),mean_delta=(wins-losses).mean())
        print(name,rec['skipped'],rec['changed'],rec['correct'],rec['mean_skips'],rec['over_budget'])
        records.append(rec)
    write('target-routing.csv',records);write('target-mask.csv',rows)
if __name__=='__main__':
    if 'stage' in sys.argv:observations()
    run()
