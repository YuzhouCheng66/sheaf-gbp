"""Fit and freeze the pointwise, pairwise, and joined comparators."""
import sys, json, csv, time, pickle
from pathlib import Path as P
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from features import U,V,pairs,prepare,relational,get
clock=time.perf_counter_ns
arms='doc pair cover edge full linear'.split()
def targets(split):
    with open('private/'+split+'key.jsonl') as f:
        labels=np.asarray([sorted(json.loads(l)['gold']) for l in f])
    y=(labels[:,None,:]==pairs[None,:,:]).all(-1)
    assert (y.sum(1)==1).all()
    return (labels[:,:,None]==np.arange(10)).any(1),y

def design(arm,x,j,c):
    if arm=='doc':return x
    a=x[...,U,:];b=x[...,V,:]
    group=[np.maximum(a,b),np.minimum(a,b)]
    if arm in ('full','linear','edge'):group.append(j)
    if arm in ('full','linear','cover'):group.append(c)
    return np.concatenate(group,axis=-1)

def train(arm):
    with np.load('private/train.npz') as f:x,j,c=[f[k] for k in ('node','join','cov')]
    point,y=targets('train')
    start=clock()
    if arm=='doc':
        xx=x.reshape(-1,x.shape[-1]);yy=point.ravel()
    else:
        rng=np.random.default_rng(142)
        r=rng.random(y.shape);r[y]=-1
        idx=np.argsort(r,axis=1)[:,:9]
        ix=(np.arange(len(y))[:,None],idx)
        yy=y[ix].ravel()
        assert yy.sum()==len(y)
        xx=design(arm,x,j,c)[ix].reshape(len(yy),-1)
    model=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=600)) if arm=='linear' else HistGradientBoostingClassifier(
        max_iter=100,learning_rate=.12,max_leaf_nodes=15,l2_regularization=1,early_stopping=False,random_state=71)
    prep=clock()
    model.fit(xx,yy)
    end=clock()
    path=P('private/models')/arm
    path.write_bytes(pickle.dumps(model,protocol=5))
    info=dict(train_rows=len(yy),features=xx.shape[1],assembly_ns=prep-start,fit_ns=end-prep,model_bytes=path.stat().st_size)
    (P('results')/(arm+'.json')).write_text(json.dumps(info,indent=2)+'\n')
    print(arm,info,flush=True)
    return model
def highest(x):
    return np.sort(np.argsort(-x,kind='stable')[:2])
def projected(scores):
    totals=np.bincount(U,weights=scores,minlength=10)+np.bincount(V,weights=scores,minlength=10)
    return highest(totals)
def joint(scores):
    # One-factor max-sum, break ties by lexicographic pair
    x=np.full((10,10),-np.inf)
    x[U,V]=scores
    i=x.max(1).argmax()
    return np.array([i,x[i].argmax()])
def infer(model,arm,split):
    rows=get(split)
    output=[];zs=[]
    rng=np.random.default_rng(8731)
    def score(row,i):
        t=clock()
        base=prepare(row)
        x=np.asarray(base[-2],np.float32)
        if arm in ('doc','pair','plain'):j=c=None
        else:j,c,rule=relational(row,base)
        tfeatures=clock()
        if arm=='plain':
            for name,arr in [('bm25',x[:,0]),('overlap',x[:,1])]:
                t0=clock();pair=highest(arr)
                output.append((i,name,*pair,tfeatures-t+clock()-t0,0))
            return
        elif arm=='rule':
            pair=pairs[rule.argmax()]
            output.append((i,arm,*pair,clock()-t,0))
            return
        mat=design(arm,x,j,c)
        z=model.decision_function(mat)
        tscore=clock()
        pair=highest(z) if arm=='doc' else pairs[z.argmax()]
        output.append((i,arm,*pair,clock()-t,0))
        zs.append(z)
        if arm=='full':
            for name,fn in [('gaussian',projected),('maxsum',joint)]:
                t0=clock();p=fn(z);elapsed=clock()-t0
                if name=='maxsum':assert np.array_equal(p,pair)
                output.append((i,name,*p,tscore-t+elapsed,0))
            t0=clock()
            a=design(arm,x,j[rng.permutation(len(j))],c)
            p=pairs[model.decision_function(a).argmax()]
            output.append((i,'shuffle',*p,tfeatures-t+clock()-t0,0))
    for row in rows[:4]:score(row,-1)
    output.clear();zs.clear()
    for i,row in enumerate(rows):score(row,i)
    with open('results/'+split+'-'+arm+'.csv','w') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(['i','policy','u','v','ns','tokens']);w.writerows(output)
    if zs:np.savez_compressed('results/'+split+'-'+arm+'.npz',z=zs)
    print(split,arm,len(output),flush=True)
if __name__=='__main__':
    arm=sys.argv[1]
    model=None
    if arm in arms:
        model=train(arm) if sys.argv[2]=='fit' else pickle.loads((P('private/models')/arm).read_bytes())
    for split in sys.argv[3:]:infer(model,arm,split)

