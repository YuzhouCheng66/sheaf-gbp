"""Exploratory diagnostics after inspecting Wino. Always refit designs inside folds."""
from loomcore import *
import glassactive as pm
key=np.tile(np.repeat([1.,-1.],5),32)
s=key[:160]
def axis(x):
 a=x.reshape(len(x),16,2,5).mean(3,keepdims=True)
 a=np.broadcast_to(a,(len(x),16,2,5)).reshape(x.shape)
 b=a.reshape(len(x),16,10).mean(2,keepdims=True)
 b=np.broadcast_to(b,(len(x),16,10)).reshape(x.shape)
 m=np.broadcast_to(x.mean(1,keepdims=True),x.shape)
 d=np.outer(x@s/len(s),s)
 return np.stack([m,d,b-m,a-b-d,x-a],axis=0)
def pmfit(X,C,T,b):
 if len(X)==64:return pm.fit(X,C,T,b)
 rng=np.random.default_rng(654961+b);losses=np.zeros(len(pm.GRID))
 for j in range(4):
  valid=np.arange(len(X))//12==j
  parts=pm.spectrum(X[~valid]);Z=X[valid];target=Z[:,T].reshape(len(Z),-1)
  for A in rng.permutation(C).reshape(2,8):
   for compressed in [False,True]:
    V=pm.inputs(Z,A,compressed)
    for i,ratio in enumerate(pm.GRID):
     cache=pm.prepare(pm.factor(parts,ratio),A,T,compressed)
     losses[i]+=np.mean((pm.predict(V,cache)-target)**2)
 return pm.factor(pm.spectrum(X),pm.GRID[int(losses.argmin())])
def lin(x,y):
 z=x-x.mean();a=z@(y-y.mean())/max(z@z,1.e-14)
 return a,y.mean()-a*x.mean()
def train_model(Y,C,T,b):
 M=fit(Y,key,32,'half','split');A=design(M,C,T,8,True)
 B,h=gc.readout(M,A,T);S=ids(A)
 model=pmfit(Y.reshape(-1,32,10),C,T,b)
 cache=pm.prepare(model,A,T,False)
 def predict(X):
  X=X.reshape(-1,8,10)
  p=(counts(X,np.arange(8))@B+h).clip(0,1);q=pm.predict(X.reshape(-1,80),cache)
  return .5+s*(p-.5),.5+s*(q-.5)
 return S,predict
def cvtrain(Y,C,T,b):
 L=[]
 for f in range(4):
  V=np.arange(64)//16==f;S,fn=train_model(Y[~V],C,T,b)
  L.append([*fn(Y[V][:,S]),.5+s*(Y[V][:,ids(T)]-.5)])
 p,q,y=[np.vstack(z) for z in zip(*L)]
 A=axis(p-q);num=(A*(y-q)).sum((1,2));den=(A*A).sum((1,2))
 return np.clip(num.sum()/den.sum(),0,1),np.clip(num/den.clip(1.e-14),0,1),lin(q.mean(1),y.mean(1))
def water(p,q):
 u=p.mean(1,keepdims=True);lo=np.full_like(u,-1.);hi=-lo
 for _ in range(36):
  t=(lo+hi)/2;low=(q+t).clip(0,1).mean(1,keepdims=True)<u
  lo=np.where(low,t,lo);hi=np.where(low,hi,t)
 return (q+(hi+lo)/2).clip(0,1)
def run(task):
 tag,b=task;Y,Z,M=sets[tag];Y=Y[b];Z=Z[b];C,T=np.flatnonzero(M[b]),np.flatnonzero(~M[b])
 (S,fn),ft=measure(lambda:train_model(Y,C,T,b))
 (a,w,cb),cv=measure(lambda:cvtrain(Y,C,T,b))
 z=lambda x:.5+(x-.5)@key[S]/len(S)
 reg=lin(z(Y[:,S]),.5+(Y[:,ids(T)]-.5)@s/len(s))
 alt={}
 for mode in ['first','oas']:
  def pre():
   model=fit(Y,key,32,'half',mode)
   return decode(model,S[::10]//10,T,True)
  alt[mode]=measure(pre,3)
 X=np.ascontiguousarray(Z[:,S]);y=.5+s*(Z[:,ids(T)]-.5);rows=[]
 for m in 'split pmfsame global first oas regression calibrated water net counts half cv axis'.split():
  def predict(x):
   p,q=fn(x);u=q.mean(1)
   if m=='split':return p
   if m=='pmfsame':return q
   if m=='water':return water(p,q)
   if m=='regression':return q+((reg[0]*z(x)+reg[1]).clip(0,1)-u)[:,None]
   if m=='calibrated':return q+((cb[0]*u+cb[1]).clip(0,1)-u)[:,None]
   if m in alt:
    (B,h),_=alt[m]
    p=.5+s*((x@B+h).clip(0,1)-.5)
   if m in ('global','first','oas'):return q+(p.mean(1)-u)[:,None]
   if m=='half':return .5*(p+q)
   if m=='cv':return q+a*(p-q)
   d=axis(p-q)
   if m=='axis':return q+np.einsum('i,ijk->jk',w,d)
   if m=='net':return q+d[0]+d[2]
   if m=='counts':return q+d[:4].sum(0)
   raise ValueError(m)
  raw,bt=measure(lambda:predict(X),5);_,sg=measure(lambda:predict(X[:1]),11)
  v=raw.clip(0,1);d=axis(raw-y);e=(d*d).mean((1,2));mse=np.mean((v-y)**2)
  assert abs(e.sum()-np.mean((raw-y)**2))<1.e-10 and mse<e.sum()+1.e-10
  if m=='water':assert np.max(np.abs(v.mean(1)-fn(X)[0].mean(1)))<1.e-9
  dt=alt[m][1] if m in alt else 0.
  rows.append(dict(rep=b,tag=tag,method=m,queries=strq(S[::10]//10),brier=mse,mae=np.abs((v-y).mean(1)).mean(),unclipped=e.sum(),single_s=sg,batch_s=bt,base_s=ft,extra_s=dt,cv_s=cv,weight=a,**{'w'+str(i):w[i] for i in range(5)},**{'d'+str(i):e[i] for i in range(5)}))
 return rows
if __name__=='__main__':
 sets={}
 for tag,path,k in [('mg',gc.P/'mg-','Y'),('lm',P/'lm-','X')]:
  with np.load(str(path)+'train.npz')as f:Y=f[k].astype(float);m=f['mask']
  with np.load(str(path)+'test.npz')as f:Z=f[k].astype(float);assert np.array_equal(m,f['mask'])
  sets[tag]=Y.reshape(-1,64,320),Z.reshape(len(Y),-1,320),m
 collect('mix',[(tag,b)for tag,(Y,Z,m)in sets.items()for b in range(len(Y))],run)
