from atriumlift import *
from sklearn.ensemble import ExtraTreesClassifier
i,n=map(int,sys.argv[1:]);P=Path('private/atrium')
arrays={};log=[]
for split in ['train','val','test']:
 files=[x for x in sorted(P.glob('*.npz'))if str(np.load(x)['split'])==split]
 assert len(files)==dict(train=16,val=6,test=18)[split]
 a=[np.load(f)for f in files]
 x=np.concatenate([d['x']for d in a]);y=np.concatenate([d['y']for d in a]);subject=np.concatenate([np.full(len(d['y']),int(d['j']))for d in a])
 arrays[split]=(x,y,subject)
x,y,s=arrays['train'];X=np.zeros_like(x[:,:,0],int)
B={k:np.empty((len(v[0]),2),int) for k,v in arrays.items()if k!='train'}
t0=time.perf_counter()
for h in [0,1]:
 for j in range(5):
  keep=np.isin(s,np.unique(s)[j::4])if j<4 else s<0
  c=ExtraTreesClassifier(n_estimators=100,max_features='sqrt',min_samples_leaf=2,random_state=7560+100*i+j+10*h,n_jobs=1).fit(x[~keep,h],y[~keep])
  if j<4:X[keep,h]=c.predict(x[keep,h])
  else:
   for k in B:B[k][:,h]=c.predict(arrays[k][0][:,h])
cost=time.perf_counter()-t0
desc=dict(seed=i)
V=np.vstack(list(B.values()))
info,p=control(desc,X,y,V,6,6,[(0,1)])
info.update(fit=cost);offset=0
for k,v in B.items():
 _,target,ids=arrays[k]
 for u in np.unique(ids):
  mask=np.flatnonzero(ids==u);dest=mask+offset
  sub={tag:[(w,H[:,dest])for w,H in L]for tag,L in p.items()}
  log+=evaluate(dict(seed=i,split=k,person=u),sub,target[mask])
 offset+=len(ids)
put('hlread'+str(i),log);put('hllift'+str(i),[info])
