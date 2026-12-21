"""Follow-up to FIELD_BRIDGE. Uses the same private measured data loader."""
import itertools
import json
from pathlib import Path
import os
import numpy as np
import field_bridge as f
from field_bridge import FRAMES,WIDTHS,CAPS,packet,quant

ZONES=[list(range(3)),list(range(3,7))]


def price(packed,b,w,u):
    loads={}
    for g,n in [(0,3),(3,4)]:
        h=3-g
        loads[g,h]=packet(1<<((7-n)*w),FRAMES)
        frames=FRAMES//n if packed else FRAMES
        for c in (range(n) if packed else [0]):
            edges=[(c,0,n-1)] if c else []
            edges.extend((i,c,1) for i in range(1,n) if i!=c)
            for i,j,k in edges:
                for a,d,x in [(g+i,g+j,f.raw_base(b)**k),(g+j,g+i,1<<(k*u))]:
                    loads[a,d]=loads.get((a,d),0)+packet(x,frames)
    return max(loads.values()),sum(loads.values())


def features(o):
    return np.concatenate([o['x'],o['keep']],axis=2)


def solve(X,y,reg):
    P=np.eye(X.shape[1]); P[-1,-1]=0
    return np.linalg.solve(X.T@X/len(X)+reg*P,X.T@y/len(X))


def mse(a,b):
    return float(((a-b)**2).mean())


def design(X):
    return np.column_stack([X.reshape(len(X),-1),np.ones(len(X))])


def task(o,study):
    train,val,test=o
    coef=solve(design(features(train)),train['y'],study['ridge']['central_lambda'])
    direct=design(features(test))@coef
    ref=mse(direct,test['y'])
    assert abs(ref-study['ridge']['central_mse'])<1.e-10
    B=coef[:-1].reshape(7,6,7)
    mask=np.zeros((7,7),bool)
    mask[:3,3:]=mask[3:,:3]=True
    def split(x,b=None):
        z=features(x)
        y=z.copy()
        if b is not None:
            y[:,:,:3]=quant(z[:,:,:3],np.array(study['ridge']['ranges']),b)*x['keep']
            y[:,[0,3]]=z[:,[0,3]]
        own=np.einsum('mij,iji->mi',z,B)+coef[-1]
        across=np.einsum('mij,ijk->mk',y,B*mask[:,None,:])
        rest=np.einsum('mij,ijk->mk',y,B*(~(mask|np.eye(7,dtype=bool)))[:,None,:])
        return own,across,rest
    own,remote,near=split(val)
    a=abs(remote).max(axis=0); d=abs(remote+near).max(axis=0)
    assert np.max(abs(sum(split(test))-direct))<1.e-10
    def predict(x,b,w,u):
        local,far,rest=split(x,b)
        h=rest+quant(far,a,w)
        z=quant(h,d,u)
        z[:,[0,3]]=h[:,[0,3]]
        return local+z
    grid=[]
    for b in WIDTHS:
        local,far,rest=split(val,b)
        for w in WIDTHS:
            h=rest+quant(far,a,w)
            for u in WIDTHS:
                z=quant(h,d,u)
                z[:,[0,3]]=h[:,[0,3]]
                grid.append((b,w,u,mse(local+z,val['y'])))
    rows=[]
    for packed in (False,True):
        prices=[price(packed,*r[:3]) for r in grid]
        for axis,limit in CAPS:
            i=f.select(grid,prices,axis,limit,0)
            b,w,u,loss=grid[i]
            assert abs(loss-mse(predict(val,b,w,u),val['y']))<1.e-10
            rows.append(dict(packed=packed,axis=axis,limit=limit,index=i,
                             price=[v/FRAMES for v in prices[i]],
                             test=mse(predict(test,b,w,u),test['y'])))
    return dict(central=ref,grid=grid,rows=rows)


def posterior(o,study,fitted,rho):
    rank=study['selected_coupled_rank']
    c=study['cases'][rank]
    model=[f.context(f.inputs(z,fitted),rho,rank) for z in o]
    ranges=[{k:np.array(v) for k,v in r.items()} for r in c['ranges']]
    sources=f.quantized_sources(model[-1],ranges)
    def scores(y):
        return [z['mu'] for z in y]
    def head(q,i,m):
        return design(np.column_stack([features(o[q])[:,i],m]))
    weights=[]
    for i in range(7):
        j=int(i>=3)
        X=head(0,i,scores(model[0])[j])
        V=head(1,i,scores(model[1])[j])
        options=[]
        for l in [1.e-6,1.e-4,.01,.1,1.]:
            beta=solve(X,o[0]['y'][:,i],l)
            options.append((mse(V@beta,o[1]['y'][:,i]),l,beta))
        weights.append(min(options,key=lambda x:x[:2]))
    def assess(mu,u=None):
        preds=[]
        for i,(_,_,coef) in enumerate(weights):
            j=int(i>=3)
            x=mu[j] if u is None or i in [0,3] else quant(mu[j],ranges[j]['mu'],u)
            preds.append(head(2,i,x)@coef)
        return mse(np.column_stack(preds),o[-1]['y'])
    rows=[]
    for i,row in enumerate(c['selected']):
        if row['objective']!='kl':continue
        b,w,u=map(int,row['evaluation'].split(','))
        mu=f.deliver(model[-1],ranges,sources,b,w)
        rows.append(dict(idx=i,test=assess(mu,u)))
    return dict(rank=rank,ridge=[p[1] for p in weights],exact=assess(scores(model[-1])),rows=rows)


def run(study):
    fold=study['fold']
    training,val,test,_=f.load('sarcos',os.environ['DATA_ROOT'],fold)
    o=[f.measured(x,f.SEED+10*fold+i) for i,x in enumerate((training,val,test))]
    a=task(o,study)
    b=posterior(o,study,*f.fit(training))
    print(fold,a['central'],b['exact'],flush=True)
    return dict(fold=fold,task=a,head=b)


if __name__=='__main__':
    field=json.loads(Path('field_bridge.json').read_text())
    Path('task_ridge.json').write_text(json.dumps([run(x) for x in field['results']],allow_nan=False)+'\n')
