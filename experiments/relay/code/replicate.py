"""Negative-sampling repeats, incidence checks and fixed-precision GBP verification."""
from pathlib import Path
from features import U,V,pairs,get,stage
from route import threshold,write,P
from learn import design,targets
import numpy as np,sys,csv,time,json
from sklearn.ensemble import HistGradientBoostingClassifier
def fits(seed):
    point,y=targets('train')
    r=np.random.default_rng(seed).random(y.shape);r[y]=-1
    ix=(np.arange(len(y))[:,None],np.argsort(r,axis=1)[:,:9])
    yy=y[ix].ravel()
    a=np.load('private/train.npz')
    X=design('full',a['node'],a['join'],a['cov'])[ix].reshape(len(yy),-1)
    m=HistGradientBoostingClassifier(max_iter=100,learning_rate=.12,max_leaf_nodes=15,l2_regularization=1,early_stopping=False,random_state=71)
    m.fit(X,yy)
    out={}
    for s in ('dev','test','confirm'):
        a=np.load('private/'+s+'.npz')
        X=design('full',a['node'],a['join'],a['cov'])
        z=m.decision_function(X.reshape(-1,X.shape[-1])).reshape(-1,45)
        if seed==142:
            assert np.allclose(np.load(P/(s+'-full.npz'))['z'],z,atol=1e-12,rtol=0)
        out[s]=z
    np.savez_compressed(P/('seed-'+str(seed)+'.npz'),**out)
    print('PASS seed',seed)
def diag():
    rs=[]
    for seed in [142,143,144,145,146]:
        d=np.load(P/('seed-'+str(seed)+'.npz'))
        for s in ('dev','test','confirm'):
            gold=np.load(P/(s+'-labels.npz'))['gold']
            z=d[s];p=pairs[z.argmax(1)];a=np.sort(z,axis=1);g=a[:,-1]-a[:,-2]
            correct=(p==gold).all(1)
            if s=='dev':
                k,t=threshold(g,correct,.005)
                continue
            skip=g>t
            expert=np.load(P/(s+'-expert.npz'))['hits']==2
            rs.append(dict(split=s,seed=seed,n=len(z),exact=correct.sum(),threshold=t,skips=skip.sum(),
                           missed=(skip&~correct).sum(),hybrid=np.where(skip,correct,expert).sum()))
    write('replicates.csv',rs)
def overlaps():
    titles={t for r in get('train') for t,b in r['docs']}
    for s in ['test','confirm']:
        docs=get(s)
        gold=np.load(P/(s+'-labels.npz'))['gold']
        a=np.load('private/'+s+'.npz')
        pair_ids=(gold[:,None,:]==pairs[None,:,:]).all(2).argmax(1)
        def select(x):
            return x[np.arange(len(x)),pair_ids]
        match=a['join'][:,:,1]>0
        assert match.shape==(len(docs),45)
        full=np.load(P/(s+'-full.npz'))['z']; ix=np.arange(len(full))
        doc=np.load(P/(s+'-doc.npz'))['z']
        pos=np.argsort(-doc,axis=1,kind='stable')
        inv=np.argsort(pos,axis=1)
        depth=inv[ix[:,None],gold].max(1)+1
        overlap=[sum(row['docs'][j][0] in titles for j in ans) for row,ans in zip(docs,gold)]
        np.savez_compressed(P/(s+'-strata.npz'),seen=overlap,hit=select(match),edges=match.sum(1),depth=depth)
def stratify():
    res=[]
    for s in ('test','confirm'):
        gold=np.load(P/(s+'-labels.npz'))['gold'];n=len(gold)
        a=np.load(P/(s+'-strata.npz'));h=a['hit'];v=a['seen'];depth=a['depth']
        methods={}
        for name in ('doc','full','cover','pair','edge','linear'):
            x=np.load(P/(s+'-'+name+'.npz'))['z']
            pred=np.sort(np.argsort(-x,axis=1,kind='stable')[:,:2],1) if name=='doc' else pairs[x.argmax(1)]
            methods[name]=(pred==gold).all(1)
        assert np.array_equal(depth==2,methods['doc'])
        for name,mask in [('new',v==0),('one',v==1),('both',v==2),('match',h),('absent',~h),
                          ('depth2',depth==2),('depth3',depth==3),('depth45',(depth>=4)&(depth<=5)),('depth6+',depth>=6)]:
            row=dict(split=s,stratum=name,n=mask.sum(),edges=a['edges'][mask].mean())
            for k,val in methods.items():row[k]=val[mask].sum()
            res.append(row)
    write('strata.csv',res)
def bp():
    out=[]
    for s in ('test','confirm'):
        z=np.load(P/(s+'-full.npz'))['z']
        for T in [0.,1.,.1]:
            w=z if T==0 else np.exp((z-z.max(1,keepdims=True))/T)
            y=np.stack([np.bincount(U,r,10)+np.bincount(V,r,10) for r in w])
            x=(y-y.sum(1,keepdims=True)/18)/8
            # Complete pairwise canonical Gaussian MRF. Off-diagonal Q_ij = 1.
            R=1.-np.eye(10)
            J=np.zeros((10,10));b=np.zeros((len(x),10,10))
            for step in range(1,129):
                den=9+J.sum(0)[:,None]-J.T
                num=y+b.sum(1)
                newb=-R*(num[:,:,None]-b.swapaxes(1,2))/den
                J=.5*J-.5*R/den;b=.5*b+.5*newb
                if step in [1,4,8,16,32,64,128]:
                    proj=(y+b.sum(1))/(9+J.sum(0))
                    idx=np.argsort(-proj,axis=1,kind='stable')[:,:2]
                    ref=np.sort(y,axis=1)[:,-2:].sum(1)
                    gap=ref-y[np.arange(len(y))[:,None],idx].sum(1)
                    err=np.max(np.abs(proj-x))
                    out.append(dict(split=s,T=T,steps=step,directed_updates=step*90,max_abs=err,
                                    nonopt=int((gap>1e-10).sum()),max_regret=gap.max()))
            assert err<1e-10 and gap.max()<1e-10
    write('gbp-iteration.csv',out)
if __name__=='__main__':
    a=sys.argv[1]
    if a=='cache':stage('confirm',4)
    elif a=='facts':overlaps()
    elif a=='report':diag();stratify();bp()
    else:fits(int(a))
