"""Paired data, graph designs, scoring."""
import sys,time,itertools,csv
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix,csgraph
from scipy.linalg import solve
R=Path('results/shift')
seeds=[17,41,73,101,137,173,211,257]
clock=time.perf_counter
def save(tag,rows):
 p=R/f'twig-{tag}.csv'
 with p.open('x',newline='')as f:
  w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)))
  w.writeheader();w.writerows(rows)
 print('saved',tag,len(rows),flush=True)
def adjacency(n,E):
 a=np.zeros((n,n))
 i,j=np.asarray(E,dtype=int).T
 a[i,j]=a[j,i]=1
 assert not np.trace(a)
 return a
def edges(a):return np.stack(np.where(np.triu(a,1)),1)
def cases():return [p+str(h) for p in ('pair','mix','avg') for h in (3,4,5)]+['p04','p08']
def gen(tag,seed):
 rng=np.random.default_rng(seed)
 if tag in ('p04','p08'):
  from jobase import load
  data,e=load(tag[1:]);a=adjacency(data.shape[1],e)
  nc,c=csgraph.connected_components(csr_matrix(a))
  nodes=np.flatnonzero(c==np.bincount(c).argmax())
  a=a[np.ix_(nodes,nodes)];d=csgraph.shortest_path(csr_matrix(a),directed=False,unweighted=True)
  i,j=np.unravel_index(d.argmax(),d.shape)
  S,T=[np.argsort(d[v],kind='stable')[:16] for v in (i,j)]
  if seed>=91700:
   rng=np.random.default_rng(seed%100000)
   root=rng.integers(len(a));S=np.argsort(d[root]+rng.random(len(a))*.01)[:16]
   g=d[S].min(0)
   win=(g if seed>100000 else -g)+rng.random(len(a))*.01
   win[S]=np.inf;T=win.argsort()[:16]
   assert len(np.intersect1d(S,T))==0
  else:assert d[np.ix_(S,T)].min()>1
  y=data[:,nodes,0].astype(float)*1000.
  B=288;tr=32*B
  u=y[:tr].reshape(32,B,-1).mean(0)
  z=y-u[np.arange(len(y))%B]
  sd=np.maximum(z[:tr].std(0),1.)
  z=z/sd
  rows=[z[:tr],z[tr:39*B],z[-14*B:]]
  return a,S,T,tuple(w[:,s].copy()for w in rows for s in (S,T)),8,sd[T],nodes
 h=int(tag[-1]);m=2**h;l=2*m-1;n=2*l
 S=np.arange(m-1,l);T=S+l
 e=[(0,l)]
 for b in [0,l]:
  e.extend((b+(i-1)//2,b+i)for i in range(1,l))
  e.extend((b+i,b+j)for i,j in zip(S,np.roll(S,1)))
 a=adjacency(n,e)
 perm=rng.permutation(m)
 x=rng.normal(size=(512+256+2048,m))
 v=x[:,perm]
 if tag.startswith('mix'):
  w=np.array([.7,.5,.4,.3]);w/=np.linalg.norm(w)
  v=sum(b*np.roll(v,j,axis=1)for j,b in enumerate(w))
 elif tag.startswith('avg'):v=np.tile(x.sum(1)[:,None]/np.sqrt(m),(1,m))
 return a,S,T,(x[:512],v[:512],x[512:768],v[512:768],x[768:],v[768:]),2*h+1,np.ones(m),np.arange(n)

def tree(a,order,force=()):
 n=len(a);p=np.arange(n);t=np.zeros_like(a)
 for i,j in itertools.chain(force,order):
  x,y=p[i],p[j]
  if x!=y:
   p[p==y]=x;t[i,j]=t[j,i]=1.
 assert t.sum()==2*(n-1)
 return t

def fosr(A,k,seed):
 a=A.copy();x=np.random.default_rng(seed).uniform(-1,1,len(a))
 def power(x):
  r=np.sqrt(a.sum(1));u=x-r*(x@r)/(r@r)
  v=u+(a@(u/r))/r
  return v/np.linalg.norm(v)
 for _ in range(5):x=power(x)
 for _ in range(k):
  z=x/np.sqrt(1+a.sum(1));p=np.outer(z,z)
  p[(a>0)|np.eye(len(a),dtype=bool)]=np.inf
  i,j=np.unravel_index(np.argmin(p),p.shape)
  a[i,j]=a[j,i]=1
  x=power(x)
 return a

def gtr(A,k):
 n=len(A);a=A.copy()
 P=np.linalg.inv(np.diag(a.sum(1))-a+1./n)-1./n
 def dist(H):return H.diagonal()[:,None]+H.diagonal()[None,:]-2*H
 for _ in range(k):
  s=dist(P@P)/(1+dist(P))
  s[np.tril_indices(n)]=-np.inf;s[a>0]=-np.inf
  i,j=np.unravel_index(np.argmax(s),s.shape)
  w=P[:,i]-P[:,j]
  P-=np.outer(w,w)/(1+w[i]-w[j]);a[i,j]=a[j,i]=1.
 return a

def design(a,S,T,data,seed):
 n=len(a);m=len(S)
 X,Y=data[:2]
 ag={'orig':a};tm={'orig':0.}
 def put(k,op,extra=0):
  t=clock();ag[k]=op();tm[k]=clock()-t+extra
 sig=seed+179
 rng=np.random.default_rng(sig)
 start=clock()
 E=edges(a);e=E[rng.permutation(len(E))]
 tord=clock()-start
 put('base',lambda:tree(a,e),tord)
 for i in range(2,5):put('base'+str(i),lambda:tree(a,E[rng.permutation(len(E))]),tord)
 start=clock()
 xc=X-X.mean(0);yc=Y-Y.mean(0)
 xc=xc/np.maximum(np.linalg.norm(xc,axis=0),1e-10)
 yc=yc/np.maximum(np.linalg.norm(yc,axis=0),1e-10)
 Z=np.abs(yc.T@xc)
 if seed>=91700:Z[a[np.ix_(T,S)]!=0]=-1.
 order=np.argsort(-Z,axis=1,kind='stable')
 pairs=[np.stack([S[order[:,j]],T],1) for j in range(4)]
 best=pairs[0];conf=np.argsort(-Z.max(1),kind='stable')
 links=best[conf]
 tc=clock()-start
 def add(g,b):
  v=g.copy();i,j=b.T;v[i,j]=v[j,i]=1.;return v
 assert not a[best[:,0],T].any()
 put('taskG',lambda:add(a,best),tc)
 for j,b in enumerate(pairs):
  put('task'+str(j+1),lambda:tree(a,e,b),tc+tord)
 put('shuffle',lambda:tree(a,e,np.stack([rng.permutation(best[:,0]),T],1)),tc+tord)
 start=clock()
 _,pred=csgraph.shortest_path(csr_matrix(a),unweighted=True,directed=False,return_predecessors=True,indices=best[:,0])
 usage=np.zeros_like(a)
 for i,(s,y) in enumerate(best):
  while y!=s:
   j=pred[i,y];assert j>=0
   usage[y,j]+=1;usage[j,y]+=1;y=j
 e2=e[np.argsort(-usage[e[:,0],e[:,1]],kind='stable')]
 put('usage',lambda:tree(a,e2),tc+tord+clock()-start)
 def rand():
  choices=edges(1-np.eye(n)-a)
  return add(a,choices[rng.choice(len(choices),m,replace=False)])
 put('rand',rand)
 put('fosr',lambda:fosr(a,m,sig))
 put('gtr',lambda:gtr(a,m))
 for k in ('rand','fosr','gtr','taskG'):assert ag[k].sum()==a.sum()+2*m
 return ag,tm,links,order,tc


def timing(fn,x,reps=9):
 z=x[:32];fn(z)
 dt=[]
 for _ in range(reps):
  t=clock();fn(z);dt.append((clock()-t)*1.e6/len(z))
 return np.median(dt)
def geom(g,S,T,dist,budget):
 d=csgraph.shortest_path(csr_matrix(g),directed=False,unweighted=True)
 b=d[np.ix_(S,T)]
 i,j=edges(g).T
 ans=dict(n=len(g),m=len(S),edges=len(i),span=d.max(),logical=int(len(i)),physical=int(dist[i,j].sum()),mind=b.min(),meand=b.mean(),reach=(b<=budget).mean(),depth=budget)
 if len(g)==4*len(S)-2:
  l=len(g)//2
  ans.update(cross=int(g[:l,l:].sum()),cutrank=np.linalg.matrix_rank(g[:l,l:]))
 return ans
def capacity(H):
 s=np.linalg.svd(H,compute_uv=False)
 return dict(modes=(s>.10).sum(),pr=(s@s)**2/max(np.sum(s**4),1.e-32),jac=(s@s)/len(s))
def scores(tag,Y,F,sd):
 assert F.shape==Y.shape and np.isfinite(F).all()
 loss=(F-Y)**2
 z=dict(mse=loss.mean(),acc=np.mean((Y>=0)==(F>=0)),rmse=np.sqrt(np.mean(loss*sd**2)))
 if tag.startswith('pair'):z['shifted']=np.mean((F-np.roll(Y,1,axis=1))**2)
 if tag in ('p04','p08'):
  for i,v in enumerate(loss.reshape(14,-1).mean(1)):z[f'b{i}']=v
 return z
