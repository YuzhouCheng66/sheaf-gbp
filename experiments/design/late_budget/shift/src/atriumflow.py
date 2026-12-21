"""Exact search over lossless-output designs in a fixed binary interface."""
import numpy as np, itertools as it,sys,csv,time
from pathlib import Path
def pair(A):
 if not A:
  yield ()
  return
 for b in A[1:]:
  for rem in pair(tuple(k for k in A[1:]if k!=b)):yield ((A[0],b),)+rem
def nest():
 for s in it.combinations(range(1,8),3):
  left=(0,)+s;right=tuple(i for i in range(8) if i not in left)
  for a in pair(left):
   for b in pair(right):
    yield np.argsort(np.ravel(a+b))
def bits(j):
 a=np.array(list(it.combinations(range(1,10),5)))
 m=np.random.default_rng(49140+j).choice(len(a),6,replace=False)
 f=np.zeros((6,10),int);f[np.arange(6)[:,None],a[m]]=1
 return f
def lut():
 u=np.arange(64)
 for t in pair(tuple(range(6))):
  v=np.array([2*((u>>a)&1)+((u>>b)&1)for a,b in t])
  for f in it.product(range(2,16,2),repeat=3):
   yield sum(((b>>x)&1)<<j for j,(b,x)in enumerate(zip(f,v)))
N=np.array(list(nest()));R=np.array(list(lut()))
assert N.shape==(315,8)and R.shape==(5145,64)and np.all(np.sort(N)==np.arange(8))
A=np.argsort(N)
def local(X,f):
 return (f[np.arange(6),X]*(1<<np.arange(6))).sum(1)
def train(s,Y,audit=False):
 tic=time.perf_counter()
 prior=Y.mean(0);ref=prior@prior
 T=np.zeros((64,1+Y.shape[1]));np.add.at(T,s,np.column_stack([np.ones(len(Y)),Y]))
 C=np.stack([(R==j)@T for j in range(8)],axis=1)
 def energy(D):
  V=D[...,1:]
  return (V*V).sum(-1)/np.maximum(1,D[...,0])
 e3=energy(C).sum(-1)/len(Y)-ref
 sums=np.stack([C[:,a].sum(1)for a in it.combinations(range(8),4)],1)
 E=energy(sums)
 ix={p:i for i,p in enumerate(it.combinations(range(8),4))}
 q=[ix[tuple(sorted(x[:4]))]for x in A[::9]]
 e1=(E[:,q]+E[:,69-np.array(q)])/len(Y)-ref
 I,J=np.triu_indices(8,1);E=energy(C[:,I]+C[:,J])
 ix={p:i for i,p in enumerate(zip(I,J))}
 g=np.array([[ix[tuple(sorted(x))]for x in a.reshape(4,2)] for a in A])
 e2=sum(E[:,q]for q in g.T)/len(Y)-ref
 e1=np.repeat(e1,9,axis=1)
 e3=np.broadcast_to(e3[:,None],e1.shape)
 G=np.array([e1,e2,e3]);D=G.max((1,2));assert min(D)>1e-10
 if audit:return D
 W=(G/D[:,None,None]).min(0)
 def select(m):
  return np.unravel_index(np.where(m>=m.max()-1e-12,W,-np.inf).argmax(),W.shape)
 idx=dict(full=select(e3),first=select(e1),mean=select(G.mean(0)),guard=select(W))
 idx['fixed']=np.unravel_index(W[:343].argmax(),W.shape)
 fixed=e3[:343].max()
 idx['fixedfull']=np.unravel_index(np.where(e3[:343]>=fixed-1e-12,W[:343],-np.inf).argmax(),W.shape)
 for b in range(15):
  lo=b*343
  for tag,q in [('local',W),('localfull',e3)]:
   H=q[lo:lo+343];V=W[lo:lo+343]
   u,v=np.unravel_index(np.where(H>=H.max()-1e-12,V,-np.inf).argmax(),H.shape)
   idx[tag+str(b)]=(lo+u,v)
 cost=time.perf_counter()-tic
 out=[]
 for tag,(r,n) in idx.items():
  M=N[n,R[r]]
  tabs=[]
  for j in range(3):
   code=M[s]>>(2-j)
   tab=np.array([Y[code==a].mean(0)if np.any(code==a)else prior for a in range(2**(j+1))])
   tabs.append(tab)
   assert abs(G[j,r,n]-np.mean(((Y-prior)**2-(Y-tab[code])**2).sum(1)))<1e-10
  out.append((dict(method=tag,branch=r,permutation=n,train=W[r,n],sec=cost),D,M,tabs))
 return out,prior
def main(j,n):
 import hashlib
 rows=[]
 for d,digest in [('04','95a3c9b720fffdb85f0330d09bfab41b0b3cad0ca86c0d7d5f3accacb4ac999a'),('08','e1d03ce74e9fb79149e6e7c37c680214822c4a285baa2f42278cacabcd25c075')]:
  p=Path('private/jo/PEMS'+d+'.npz')
  with p.open('rb')as fh:assert hashlib.file_digest(fh,'sha256').hexdigest()==digest
  X=np.load(p)['data'][:,:,0].astype(float)
  assert np.isfinite(X).all()
  groups=np.random.default_rng(98600+int(d)).permutation(X.shape[1])[:X.shape[1]//6*6].reshape(-1,6)
  for g in range(j,len(groups),n):
   ids=groups[g];a=X[:int(.7*len(X)),ids];b=X[int(.8*len(X)):,ids]
   med=np.median(a[:-3],axis=0)
   def code(x):return (x[:-3]>=med)@(1<<np.arange(6))
   s=code(a);w=code(b)
   def vals(x):return np.column_stack([x[3:],x[3:].sum(1)])
   mu=vals(a).mean(0);sd=vals(a).std(0)
   assert min(sd)>0
   models=[]
   for rho in [0.,.25,.5,.75,1.]:
    weights=np.sqrt([(1-rho)/6]*6+[rho])
    Y=(vals(a)-mu)/sd*weights
    out,prior=train(s,Y)
    raw=np.array([Y[s==h].mean(0)if np.any(s==h)else prior for h in range(64)])
    models.append((rho,weights,out,prior,raw))
   for rho,weights,out,prior,raw in models:
    V=(vals(b)-mu)/sd*weights
    P=train(w,V,True)+np.sum((V.mean(0)-prior)**2);base=np.mean(((V-prior)**2).sum(1))
    q=np.mean(((V-raw[w])**2).sum(1))
    for info,D,M,tabs in out:
     loss=np.array([np.mean(((V-tab[M[w]>>(2-h)])**2).sum(1))for h,tab in enumerate(tabs)])
     assert np.all(base-loss<=P+1e-9)
     rows.append(dict(district=d,group=g,stations=' '.join(map(str,ids)),fit=len(s),test=len(w),task=rho,**info,base=base,raw=q,d1=D[0],d2=D[1],d3=D[2],l1=loss[0],l2=loss[1],l3=loss[2],worst=min((base-loss)/D),p1=P[0],p2=P[1],p3=P[2],audit=min((base-loss)/P)))
 with open(f'results/shift/atrium-flow{j}.csv','x')as fh:
  w=csv.DictWriter(fh,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
if __name__=='__main__':main(*map(int,sys.argv[1:]))
