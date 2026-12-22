"""Training, validation and independent reference for the MPI forecast test."""
import os,json
from pathlib import Path
import numpy as np
import decisions as dc
import matched
from menu import policy

REG=dc.REGIONS
NAMES=('fixed-full','fixed-selected','rotate-full','rotate-selected',
       'native','weighted','allgather')


def codes(m):
    return np.where(m.all(axis=2),3,m.argmin(axis=2))


def forecast_table(tr,va,te,fold,reg):
    C=dc.distribution(tr)
    matched.COV=C
    masks=(np.arange(4**7)[:,None]//(4**np.arange(7)))%4
    empty={'x':np.zeros((len(masks),7,3)),'y':np.zeros((len(masks),7)),
           'keep':masks[:,:,None]!=np.arange(3)[None,None,:]}
    archive=dc.model(C,reg,empty)
    assert np.array_equal(codes(empty['keep']),masks)
    doc=json.loads(Path('decisions.json').read_text())[fold]
    match=json.loads(Path('matched.json').read_text())[fold]
    records={d['method']:d for d in doc['records']}
    assert doc['fold']==fold==match['fold']
    da=dc.model(C,reg,va)
    dt=dc.model(C,reg,te)
    reference={}
    out={}
    for name in NAMES:
        rot=not name.startswith('fixed')
        i=1+8*int(rot)
        label='mm' if name=='weighted' else name
        direct=name=='allgather'
        if label in ('mm','native'):
            best=match['results'][label]
            sel=[g['grid'][g['selected']] for g in best['regions']]
            widths=[v[2] for v in sel]
            def contexts(m):
                views=dc.contexts(m,'full')
                for g,(_,idx,w) in enumerate(sel):
                    if label=='native':
                        views[g]=matched.native(views[g],m['models'][g],tuple(idx))
                    else:
                        views[g]=policy(m,C,len(idx),'mm',None)[g]
                return views
            u=6
            target=best['test']
        else:
            def select(r):
                d=records[r];row=d['rows'][i]
                b,w,u,loss,*_=d['grid'][row['idx']]
                p,s=row['price']
                return loss,s,p,r,b,w,u
            method=min(range(1,5),key=select) if name.endswith('selected') else 'full'
            _,_,_,_,b,w,u=select(method)
            assert b==6
            target=records[method]['oracle_test' if direct else 'rows']
            target=target[0] if direct else target[i]['test'][0]
            def contexts(m):return dc.contexts(m,method)
            widths=[[w]*(len(r) if method=='full' else min(len(r),method)) for r in REG]
        valid=contexts(da)
        test=contexts(dt)
        table=contexts(archive)
        xscale,cal=dc.pre(da,valid,'full')
        forecast=[]
        for g,z in enumerate(table):
            R=z['Q']
            if R is None:R=np.broadcast_to(np.eye(z['n']),z['V'].shape).copy()
            forecast.append(dict(left=z['left'],right=z['right'],Q=R,V=z['V'],
                                 w=widths[g],a=cal[g][0],scale=cal[g][1]))
        out[name]=dict(regions=forecast,xscale=xscale.reshape(7,3),rotate=rot,u=u)
        xx=dt['X'] if direct else matched.source(dt,xscale)
        expected=[]
        for g,y in enumerate(test):
            l,r=matched.compute(y,xx)
            if not direct:
                r=np.column_stack([dc.quant(t,s,w) for t,s,w in zip(r.T,cal[g][0],widths[g])])
            mu=l+(dc.mat(y['Q'],r) if y['Q'] is not None else r)
            expected.append((mu,mu if direct else dc.quant(mu,cal[g][1],u),y['V']))
        reference[name]=(expected,target)
        print('setup',fold,name,flush=True)
    rid=dc.contexts(dt,'ridge')
    rr=dc.pre(da,dc.contexts(da,'ridge'),'ridge')
    mus=dc.combine(rid,rr,'ridge',dc.parts(dt,rid,rr,'ridge',None),None)
    ridge=[(m,m,np.broadcast_to(y['V'],(len(m),)+y['V'].shape[1:])) for m,y in zip(mus,rid)]
    return out,reference,ridge


def prepare(fold):
    tr,v,t,meta=dc.load('sarcos',os.environ['DATA_ROOT'],fold)
    train,val,test=[dc.measured(x,dc.SEED+10*fold+i) for i,x in enumerate((tr,v,t))]
    plans,oracle,ridge=forecast_table(tr,val,test,fold,dc.ridge(train,val))
    local=[np.column_stack([test['x'][:,i,:],codes(test['keep'])[:,i]]) for i in range(7)]
    return local,plans,oracle,ridge,test['y'],meta
