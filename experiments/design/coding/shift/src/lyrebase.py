import sys,time,csv,hashlib,ctypes as ct,itertools as it
import numpy as np
from pathlib import Path
def put(name,a):
 with open('results/shift/lyre-'+name+'.csv','x')as f:
  z=csv.DictWriter(f,fieldnames=list(a[0]));z.writeheader();z.writerows(a)
def pair(A):
 if not A:yield ();return
 for b in A[1:]:
  for rest in pair([q for q in A[1:] if q!=b]):yield ((A[0],b),)+rest
P=list(pair(list(range(6))))
def relaybook(kind):
 B={}
 for i,j in it.product(range(3),repeat=2):
  if kind in ('low','high') and (i!=j or i!=(0 if kind=='low'else 2)):continue
  for f in range(2,16,2):
   a=np.array([(f>>(2*(x==i)+(y==j)))&1 for x,y in it.product(range(3),repeat=2)])
   B.setdefault(tuple(a^a[0]),(i,j,f if not a[0]else 15-f))
 assert len(B)==(51 if kind=='all'else 7)
 return np.array(list(B)),list(B.values())
def panels(j,n,districts=('04','08'),suffix=''):
 for d in districts:
  p=Path('private/jo/PEMS'+d+'.npz')
  dig={'04':'95a3c9b720fffdb85f0330d09bfab41b0b3cad0ca86c0d7d5f3accacb4ac999a','08':'e1d03ce74e9fb79149e6e7c37c680214822c4a285baa2f42278cacabcd25c075'}
  if d in dig:
   with p.open('rb')as fh:assert hashlib.file_digest(fh,'sha256').hexdigest()==dig[d]
  X=np.load(p)['data'][:,:,0].astype(float);assert np.isfinite(X).all()
  groups=np.random.default_rng(98600+int(d)).permutation(X.shape[1])[:X.shape[1]//6*6].reshape(-1,6)
  for g in range(j,len(groups),n):
   ids=groups[g];a=X[:int(.7*len(X)),ids];b=X[int(.8*len(X)):,ids]
   q=np.quantile(a[:-3],[1/3,2/3],axis=0)
   def code(x):return (x[:-3]>=q[0]).astype(int)+(x[:-3]>=q[1])
   def vals(x):return np.column_stack([x[3:],x[3:].sum(1)])
   ma=vals(a);mb=vals(b)
   if suffix=='clock':
    profile=np.array([ma[h::288].mean(0)for h in range(288)])
    ma=ma-profile[np.arange(len(ma))%288];mb=mb-profile[(int(.8*len(X))+np.arange(len(mb)))%288]
   mu=ma.mean(0);sd=ma.std(0);assert min(sd)>0
   scale=np.sqrt([1/6]*6+[1])/sd
   yield dict(panel=d,unit=g),code(a),code(b),(ma-mu)*scale,(mb-mu)*scale,a[:-3],b[:-3]
def sufficient(X,Y):
 t=np.zeros((729,8));np.add.at(t,X@(3**np.arange(5,-1,-1)),np.column_stack([np.ones(len(Y)),Y]))
 return (t/len(X)).reshape((3,)*6+(8,))
def markers(t,order,B):
 q=t.transpose(*(sum(order,())+(6,))).reshape(9,9,9,8)
 h=np.stack([1-B,B],1).astype(float)
 a=np.einsum('ahi,ijkd->ahjkd',h,q,optimize=True)
 a=np.einsum('bwj,ahjkd->ahbwkd',h,a,optimize=True)
 a=np.einsum('czk,ahbwkd->abchwzd',h,a,optimize=True)
 return np.ascontiguousarray(a.reshape(-1,8,8))
def lookup(u,word,kind):
 B,C=relaybook(kind);l=len(B)
 p,h=divmod(int(u),l**3)
 order=P[p];codes=np.unravel_index(h,(l,l,l))
 z=[C[q]for q in codes]
 raw=np.array(list(it.product(range(2),repeat=6)))
 states=sum(((int(f)>>(raw[:,a]*2+raw[:,b]))&1)<<(2-i) for i,((a,b),(_,_,f)) in enumerate(zip(order,z)))
 leaves=np.zeros(6,int)
 for (a,b),(s,t,f)in zip(order,z):leaves[a]=s;leaves[b]=t
 return leaves,np.array(list(map(int,word)))[states]
def send(X,leaves,L):return L[(X==leaves)@(1<<np.arange(5,-1,-1))]
def tables(s,Y):
 out=[]
 for k in (2,1,0):
  h=s>>k;T=np.zeros((8>>k,Y.shape[1]));np.add.at(T,h,Y)
  out.append(T/np.maximum(np.bincount(h,minlength=len(T))[:,None],1))
 return out
def regress(s,Y,T):
 return np.array([np.mean(((Y-Q[s>>k])**2).sum(1))for k,Q in zip((2,1,0),T)])
def estimate(s,w,Y,V):
 T=tables(s,Y)
 return np.mean((Y*Y).sum(1))-regress(s,Y,T),regress(w,V,T)
def run(dll,T,B,fit,d=None):
 start=time.perf_counter()
 if d is None:d=np.zeros((2,3))
 ids=np.full((2,3,9),-1,np.int32);sol=np.zeros((2,3,3))
 for passid in fit:
  for j,order in enumerate(P):
   m=markers(T,order,B)
   for h in [0,1]:
    u=dll.design(len(m),*(ct.c_void_p(x.ctypes.data)for x in (m,d[h],ids[h],sol[h])),2*h+passid,j*len(m))
    assert u==0
  assert d.min()>0
 return d,ids,sol,time.perf_counter()-start
def bind(src):
 lib=ct.CDLL(src);lib.design.argtypes=[ct.c_int]+[ct.c_void_p]*4+[ct.c_int,ct.c_int]
 return lib
