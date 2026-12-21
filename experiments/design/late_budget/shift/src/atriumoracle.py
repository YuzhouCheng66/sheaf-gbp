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
def train(X,y,task,f,audit=False):
 tic=time.perf_counter()
 s=local(X,f);T=np.bincount(s*10+y,minlength=640).reshape(64,10)
 Z=np.column_stack([np.sqrt((1-task)/.9)*np.eye(10),np.sqrt(task/8.25)*(np.arange(10.)-4.5)])
 Y=Z[y];prior=Y.mean(0);ref=prior@prior
 C=np.stack([(R==j)@T.astype(float)for j in range(8)],axis=1)
 assert np.all(C.sum(1)==T.sum(0))
 def energy(D):
  V=D@Z
  return (V*V).sum(-1)/np.maximum(1,D.sum(-1))
 e3=energy(C).sum(-1)/len(y)-ref
 sums=np.stack([C[:,a].sum(1)for a in it.combinations(range(8),4)],1)
 E=energy(sums)
 ix={p:i for i,p in enumerate(it.combinations(range(8),4))}
 q=[ix[tuple(sorted(x[:4]))]for x in A[::9]]
 e1=(E[:,q]+E[:,69-np.array(q)])/len(y)-ref
 I,J=np.triu_indices(8,1);E=energy(C[:,I]+C[:,J])
 ix={p:i for i,p in enumerate(zip(I,J))}
 g=np.array([[ix[tuple(sorted(x))]for x in a.reshape(4,2)] for a in A])
 e2=sum(E[:,q]for q in g.T)/len(y)-ref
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
 return out,prior,Z
def main(j):
 k=j%5;fam=['trees','krr'][j//5];p=Path('private/ic')
 d=np.load(p/f'{fam}{k}.npz')
 X=d['oof'].argmax(2);V=d['test'].argmax(2)
 y=np.load(p/f'train{k}.npy').astype(int)
 items=[];rows=[]
 for i in range(12):
  f=bits(i);s=local(V,f)
  for task in [0.,.25,.5,.75,1.]:
   out,prior,Z=train(X,y,task,f);items.append((s,i,task,out,prior,Z))
 y=np.load(p/f'test{k}.npy').astype(int)
 for s,i,task,out,prior,Z in items:
  P=train(V,y,task,bits(i),True)
  Y=Z[y];base=np.mean(((Y-prior)**2).sum(1))
  for info,D,M,tabs in out:
   loss=np.array([np.mean(((Y-tab[M[s]>>(2-h)])**2).sum(1))for h,tab in enumerate(tabs)])
   rat=(base-loss)/D
   assert np.all(base-loss<=P+1e-10)
   rows.append(dict(family=fam,fold=k,seed=i,task=task,**info,base=base,d1=D[0],d2=D[1],d3=D[2],l1=loss[0],l2=loss[1],l3=loss[2],worst=min(rat),p1=P[0],p2=P[1],p3=P[2],audit=min((base-loss)/P)))
 with open(f'results/shift/atrium-oracle{j}.csv','x')as fh:
  w=csv.DictWriter(fh,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
if __name__=='__main__':main(int(sys.argv[1]))
