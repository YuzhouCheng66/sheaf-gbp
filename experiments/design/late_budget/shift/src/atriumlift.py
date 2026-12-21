from atriumbase import *
from sklearn.linear_model import LogisticRegression
def control(desc,X,y,V,m,K,pairs):
 t0=time.perf_counter()
 X=np.asarray(X,int);y=np.asarray(y,int);V=np.asarray(V,int)
 Z=calc(X,y,m,K,pairs);timefit=time.perf_counter()-t0
 if min(Z[:,:2].max(0))<1e-12:
  pick=0
 else:
  _,W=opts(Z);pick=W['guard'][0][0]
 _,_,pid,i,j,h=Z[pick];a,b=pairs[int(pid)]
 B=book(m).astype(int);_,lookup=parts[int(h)]
 def route(x):return lookup[2*B[int(i),x[:,a]]+B[int(j),x[:,b]]]
 src=route(X);msg=route(V);prior=np.bincount(y,minlength=K)/len(y)
 outcome={s:[]for s in ['lift','affine','lift5','affine5','bitlogit']}
 costs={};times={}
 for k in [1,0]:
  n=2 if k else 4
  z=np.bincount((src>>k)*K+y,minlength=n*K).reshape(n,K)
  H=np.arange(n)[:,None]
  A=np.column_stack([np.ones(n),H%2,H//2])[:,:2 if k else 3]
  for alpha,suffix in [(0,''),(5,'5')]:
   t=time.perf_counter()
   cnt=z.sum(1)+alpha
   T=(z+alpha*prior)/np.maximum(cnt[:,None],1);T[cnt==0]=prior
   d=np.sqrt(cnt)[:,None];R=A@np.linalg.lstsq(A*d,T*d,rcond=None)[0]
   if not alpha:R[cnt==0]=prior
   loss=np.sum(cnt[:,None]*(R-T)**2)/cnt.sum()
   theory=0. if k or not min(cnt) else np.sum((T[0]-T[1]-T[2]+T[3])**2)/(np.sum(1./cnt)*cnt.sum())
   assert abs(loss-theory)<1.e-10
   if not k:
    costs['gap'+suffix]=loss;costs['formula'+suffix]=theory
    if not alpha:
     g=np.sum(cnt[:,None]*(T-prior)**2)/len(y);assert abs(g-Z[pick,1])<1e-9
   for name,Q in [('lift',T),('affine',R)]:
    outcome[name+suffix].append(Q[msg>>k])
    if not k:
     t=time.perf_counter()
     for _ in range(100):o=Q[msg]
     times[name+suffix]=(time.perf_counter()-t)*1e6/(100*len(msg))
  start=time.perf_counter()
  if len(set(y))>1:
   f=LogisticRegression(C=1.,max_iter=200).fit(A[src>>k,1:],y)
   pred=np.zeros((n,K));pred[:,f.classes_]=f.predict_proba(A[:,1:])
  else:pred=np.tile(prior,(n,1))
  outcome['bitlogit'].append(pred[msg>>k])
  if not k:
   times['logfit']=time.perf_counter()-start
   t=time.perf_counter()
   for _ in range(100):o=pred[msg]
   times['bitlogit']=(time.perf_counter()-t)*1e6/(100*len(msg))
 P={key:[(1.,np.stack(val))]for key,val in outcome.items()}
 return dict(**desc,sec=timefit,**costs,**times),P
def basic():
 cases=[];err=0.
 for seed in range(30):
  rng=np.random.default_rng(52140+seed);m=3+seed%2;K=3
  X=rng.integers(m,size=(53,2));y=rng.integers(K,size=53)
  R=calc(X,y,m,K,[(0,1)]);D,M=opts(R)
  brute=[];prior=np.bincount(y,minlength=K)/len(y)
  for f,g in it.product(book(m).astype(int),repeat=2):
   s=2*f[X[:,0]]+g[X[:,1]]
   tbl=np.bincount(s*K+y,minlength=4*K).reshape(4,K)
   # All maps of four input states to the four possible words; allow empty bins and redundant descriptions.
   maps=np.indices((4,4,4,4)).reshape(4,-1).T
   h=[]
   for q in (maps//2,maps):
    a=np.eye(4)[q].transpose(0,2,1)@tbl
    h.append(((a*a).sum(2)/np.maximum(a.sum(2),1)).sum(1)/len(y)-prior@prior)
   brute.append(np.stack(h,1))
  T=np.vstack(brute)
  w=max(abs(T.max(0)-D));g=max(np.min(T/D,axis=1))
  e=abs(g-min(R[M['guard'][0][0],:2]/D))
  assert max(w,e)<1.e-11
  cases.append(dict(seed=seed,m=m,count=len(T),error=max(w,e)))
 put('brute',cases)
if __name__=='__main__':
 i,n=map(int,sys.argv[1:]);rows=[];scores=[]
 if i==0:basic()
 for j in range(i,10,n):
  k=j%5;fam=['trees','krr'][j//5];D=Path('private/ic');d=np.load(D/f'{fam}{k}.npz')
  X=d['oof'].argmax(2);V=d['test'].argmax(2);y=np.load(D/f'train{k}.npy').astype(int);preds=[]
  for a,b in blocks(range(6)):
   desc=dict(data=fam,key=str(d['names'][a])+'-'+str(d['names'][b]),fold=k,budget=1600)
   info,p=control(desc,X,y,V,10,10,[(a,b)])
   rows.append(info);preds.append((desc,p))
  t=np.load(D/f'test{k}.npy').astype(int)
  for desc,p in preds:scores+=evaluate(desc,p,t)
 D=Path('private/jq')
 for j,folder in enumerate(sorted((D/'input').glob('*'))):
  if j%n!=i:continue
  for s in range(20):
   d=np.load(folder/f'{s}.npz');K=int(d['K']);V=d['E'].astype(int)+1;preds=[]
   for b in [25,100]:
    if len(d['G'])<b:continue
    X=d['A'][:b].astype(int)+1;y=d['G'][:b].astype(int)
    top=np.argsort(-np.mean((X-1)==y[:,None],0),kind='stable')[:2]
    desc=dict(data='judge',key=folder.name,fold=s,budget=b)
    info,p=control(desc,X,y,V,K+1,K,[tuple(top)])
    rows.append(info);preds.append((desc,p))
   t=np.load(D/'truth'/folder.name/f'{s}.npz')['G'].astype(int)
   for desc,p in preds:scores+=evaluate(desc,p,t)
 put('lift'+str(i),rows);put('read'+str(i),scores)
