"""Outer score predictions and four-block cross-fitted expert scores. Never loads test label files."""
import sys,itertools,pickle
from pathlib import Path
from time import perf_counter as now
import numpy as np,pandas as pd
from scipy.linalg import solve
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.ensemble import ExtraTreesClassifier
D=Path('private/ic');R=Path('results/shift')
def model(kind,x,y,seed):
 sc=StandardScaler().fit(x);z=sc.transform(x)
 if kind=='krr':
  g=.5/np.mean((z**2).sum(1))
  K=rbf_kernel(z,gamma=g);K.flat[::len(y)+1]+=.03
  alpha=solve(K,np.eye(10)[y],assume_a='pos')
  return (sc,z,g,alpha)
 if kind=='trees':clf=ExtraTreesClassifier(n_estimators=160,max_features='sqrt',random_state=seed,n_jobs=1)
 else:clf=SVC(C=5.,kernel='rbf',gamma='scale')
 return (sc,clf.fit(z,y))
def predict(kind,mdl,x):
 z=mdl[0].transform(x)
 if kind=='krr':return rbf_kernel(z,mdl[1],gamma=mdl[2])@mdl[3]
 if kind=='trees':return mdl[1].predict_proba(z)
 return mdl[1].predict(z)
def main(kind):
 assert kind in ['trees','krr','early']
 data=dict(np.load(D/'groupviews.npz'));fold=data.pop('fold');gid=data.pop('gid')
 items=list(data.items());rows=[]
 if kind=='early':
  items=[(a+'_'+b,np.hstack((x,z))) for (a,x),(b,z) in itertools.combinations(items,2)]+[('all',np.hstack([v for k,v in items]))]
 for i in range(5):
  y=np.load(D/f'train{i}.npy');group=fold[fold!=i]
  assert len(y)==1600
  out=[];oof=[]
  for j,(key,x) in enumerate(items):
   start=now();a=x[fold!=i];b=x[fold==i]
   if kind!='early':
    post=np.empty((len(a),10))
    for v in sorted(set(group)):
     m=group==v
     lean=model(kind,a[~m],y[~m],91020+i*1000+j*10+int(v))
     post[m]=predict(kind,lean,a[m])
    oof.append(post)
   h=now()
   top=model(kind,a,y,73001+i*1000+j)
   end=now()
   store=len(pickle.dumps(top,protocol=5))
   t=now()
   est=predict(kind,top,b)
   us=(now()-t)*1e6/len(b)
   assert np.isfinite(est).all()
   out.append(est)
   rows.append(dict(family=kind,fold=i,view=key,dimensions=x.shape[1],oof_s=h-start,train_s=end-h,pipe_us=us,model_bytes=store))
  print(kind,i,flush=True)
  with (D/f'{kind}{i}.npz').open('xb') as f:np.savez(f,oof=np.stack(oof,1) if oof else np.empty(0),test=np.stack(out,1),names=np.array([k for k,x in items]))
 pd.DataFrame(rows).to_csv(R/f'ic-expert-{kind}.csv',index=False,mode='x')
if __name__=='__main__':main(sys.argv[1])
