"""Post-hoc sensitivity to matched directional budgets. See MATCHED.md."""
import os,json,time
from pathlib import Path
from itertools import combinations
import numpy as np
from decisions import (REGIONS,SEED,load,measured,ridge,distribution,model,contexts,T,
                       scales,mat,quant,price,ndtr)
from menu import policy,compare


def allocation(count,bits=12):
    for points in combinations(range(1,bits),count-1):
        yield tuple(y-x for x,y in zip((0,)+points,points+(bits,)))


def native(z,o,idx):
    B=o['B']
    D=o['D']
    S=B@D@T(B)
    U=S[:,:,idx]@np.linalg.pinv(S[:,idx,:][:,:,idx],hermitian=True,rcond=1.e-10)
    R=B[:,idx,:]
    P=U@R
    res=B-P
    cov=o['V']+res@D@T(res)
    if len(idx)==o['n']:assert abs(P-B).max()<1.e-6
    return dict(z,left=o['A']-P@o['G'],right=R,Q=U,V=cov,
                sd=np.sqrt(np.einsum('di,mij,dj->md',z['dirs'],cov,z['dirs'])))


def methods(m):
    result={}
    base=contexts(m,'full')
    for rank in range(1,5):
        for label in ['cca','mm']:
            result[label,rank]=policy(m,None if label=='cca' else COV,rank,label,None)
    for i,(o,y) in enumerate(zip(m['models'],base)):
        for k in range(1,o['n']+1):
            for idx in combinations(range(o['n']),k):
                result['native',i,idx]=native(y,o,idx)
    return result


def source(m,r):
    q=quant(m['X'],r,6)*m['mask']
    q[:,[0,1,2,9,10,11]]=m['X'][:,[0,1,2,9,10,11]]
    return q


def compute(y,x):
    return mat(y['left'],x[:,y['i']]),mat(y['right'],x[:,y['j']])


def calibrate(y,x):
    l,r=compute(y,x)
    return scales(r),scales(l+mat(y['Q'],r))


def score(y,q,ranges,widths):
    l,r=q
    a,d=ranges
    msg=np.column_stack([quant(r[:,i],a[i],w) for i,w in enumerate(widths)])
    mu=l+mat(y['Q'],msg)
    losses=0.
    for z,k in [(mu,1),(quant(mu,d,6),y['n']-1)]:
        p=ndtr((z@y['dirs'].T-y['th'])/y['sd'])
        losses=losses+k*np.mean((p-y['event'])**2,axis=1)/y['n']
    return losses


def run(fold):
    global COV
    tr,v,t,_=load('sarcos',os.environ['DATA_ROOT'],fold)
    train,val,test=[measured(x,SEED+10*fold+i) for i,x in enumerate((tr,v,t))]
    COV=distribution(tr)
    reg=ridge(train,val)
    va,te=[model(COV,reg,o) for o in (val,test)]
    r=scales(va['X'])
    X=source(va,r)
    Y=source(te,r)
    vmodels=methods(va)
    tmodels=methods(te)
    results={}
    errors={}
    for label in ['native','cca','mm']:
        tic=time.perf_counter()
        regional=[]
        total=0.
        for i,g in enumerate(REGIONS):
            options=[]
            keys={}
            for rank in range(1,len(g)+1):
                sets=combinations(range(len(g)),rank) if label=='native' else [tuple(range(rank))]
                for idx in sets:
                    if label=='native':
                        y=vmodels[label,i,idx]
                        z=tmodels[label,i,idx]
                    else:
                        y=vmodels[label,rank][i]
                        z=tmodels[label,rank][i]
                    ranges=calibrate(y,va['X'])
                    keys[idx]=z,ranges
                    parts=compute(y,X)
                    for widths in allocation(rank):
                        loss=score(y,parts,ranges,widths)
                        options.append((float(loss.mean()),idx,widths))
            j=min(range(len(options)),key=lambda j:options[j])
            val_loss,idx,w=options[j]
            z,ranges=keys[idx]
            test_loss=score(z,compute(z,Y),ranges,w)
            total=total+len(g)*test_loss/7
            regional.append(dict(grid=options,selected=j,test=float(test_loss.mean())))
            print(fold,label,i,len(options),options[j],float(test_loss.mean()),flush=True)
        errors[label]=total
        results[label]=dict(regions=regional,test=float(total.mean()),seconds=time.perf_counter()-tic)
    prices=price(2,True,6,6,6)
    assert prices==price(3,True,6,4,6)
    return dict(fold=fold,prices=prices,results=results,
                intervals={label:compare(errors['native'],errors[label]) for label in ('cca','mm')})


if __name__=='__main__':
    Path('matched.json').write_text(json.dumps([run(0),run(1)],allow_nan=False)+'\n')
