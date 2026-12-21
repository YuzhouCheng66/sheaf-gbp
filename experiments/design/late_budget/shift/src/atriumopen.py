"""Arbitrary collector. No dependency on the fitted design of the previous experiment."""
import numpy as np, csv,ctypes as ct,time,hashlib,sys,itertools
from pathlib import Path
from atriumsix import R,local,bits
j,n=map(int,sys.argv[1:3]);dll=ct.CDLL(sys.argv[3])
ptr=ct.c_void_p
dll.design.argtypes=[ct.c_int,ptr,ptr,ptr,ptr,ct.c_int]
dll.design.restype=ct.c_int
mask=((np.arange(256)[:,None]>>np.arange(8))&1).astype(float)
def search(E,evalonly=False):
 E=np.ascontiguousarray(E,np.float64);D=np.zeros(3);I=np.zeros((3,9),np.int32);S=np.zeros((3,3))
 assert E.shape[1]==256 and E.min()>=0
 assert 0==dll.design(len(E),*(ptr(a.ctypes.data)for a in (E,D,I,S)),int(evalonly))
 return D,I,S
def test():
 # Padded four-state cases. Exhaust all 4096 word assignments.
 raw=np.array(list(itertools.product(range(8),repeat=4)))
 for seed in range(12):
  u=np.random.default_rng(1146+seed)
  B=u.normal(size=(4,3));B-=B.mean(0)
  E=((mask[:,:4]@B)**2).sum(1)/np.maximum(mask[:,:4].sum(1),1)
  Z=np.stack([sum(E[((raw>>k)==a)@(1<<np.arange(4))]for a in range(8>>k))for k in [2,1,0]],1)
  D,I,S=search(E[None,:]);assert np.max(abs(D-Z.max(0)))<1.e-10
  w=(Z/D).min(1)
  assert abs(w.max()-(S[0]/D).min())<1e-10
  assert abs(Z.sum(1).max()-S[1].sum())<1e-10
  assert abs(w[Z[:,2]>=D[2]-1e-12].max()-(S[2]/D).min())<1e-10
if j==0:test()
def build(s,Y,prior):
 T=np.zeros((64,1+Y.shape[1]));np.add.at(T,s,np.column_stack([np.ones(len(Y)),Y-prior]))
 C=np.stack([(R==h)@T for h in range(8)],axis=1)
 E=np.empty((len(R),256))
 for i in range(0,len(R),256):
  z=mask@C[i:i+256];E[i:i+len(z)]=np.einsum('ijk,ijk->ij',z[:,:,1:],z[:,:,1:])/np.maximum(1,z[:,:,0])
 return E/len(s)
rows=[];blocks=[]
def run(name,unit,fold,rep,t,s,w,Y,V):
 tic=time.perf_counter()
 prior=Y.mean(0)
 D,I,S=search(build(s,Y,prior));sec=time.perf_counter()-tic
 assert D.min()>0 and abs(S[2,2]-D[2])<2e-11
 assert min(S[0]/D)+1.e-10>=max(min(S[i]/D)for i in (1,2))
 P,_,_=search(build(w,V,prior),True)
 base=((V-prior)**2).sum(1)
 for h,tag in enumerate(['guard','mean','full']):
  r=I[h,0];M=I[h,1:][R[r]]
  costs=[];check=[]
  for k in (2,1,0):
   src=M[s]>>k;dest=M[w]>>k
   tab=np.array([Y[src==a].mean(0)if np.any(src==a)else prior for a in range(8>>k)])
   check.append(np.mean(((Y-prior)**2-(Y-tab[src])**2).sum(1)))
   costs.append(((V-tab[dest])**2).sum(1))
  assert np.max(abs(np.array(check)-S[h]))<1e-9
  G=base-np.array(costs);g=G.mean(1)
  assert np.all(g<=P+1.e-9)
  desc=dict(panel=name,unit=unit,fold=fold,rep=rep,rho=t,method=tag)
  rows.append(dict(**desc,branch=r,collector=''.join(map(str,I[h,1:])),sec=sec,train=min(S[h]/D),base=base.mean(),d1=D[0],d2=D[1],d3=D[2],p1=P[0],p2=P[1],p3=P[2],l1=base.mean()-g[0],l2=base.mean()-g[1],l3=base.mean()-g[2],worst=min(g/D),audit=min(g/P)))
  if name in ['04','08']:
   for a in range(0,len(w),288):
    z=min(a+288,len(w));drop=(G.sum(1)-G[:,a:z].sum(1))/(len(w)-z)
    blocks.append(dict(**desc,day=a//288,kept=len(w)-z,score=min(drop/P)))
if j<10:
 k=j%5;fam=['trees','krr'][j//5];p=Path('private/ic')
 d=np.load(p/f'{fam}{k}.npz')
 X=d['oof'].argmax(2);V=d['test'].argmax(2)
 y=np.load(p/f'train{k}.npy').astype(int);z=np.load(p/f'test{k}.npy').astype(int)
 for i in range(12):
  f=bits(i)
  for t in (0.,.25,.5,.75,1.):
   Z=np.column_stack([np.sqrt((1-t)/.9)*np.eye(10),np.sqrt(t/8.25)*(np.arange(10.)-4.5)])
   run(fam,i,k,0,t,local(X,f),local(V,f),Z[y],Z[z])
for d,digest in [('04','95a3c9b720fffdb85f0330d09bfab41b0b3cad0ca86c0d7d5f3accacb4ac999a'),('08','e1d03ce74e9fb79149e6e7c37c680214822c4a285baa2f42278cacabcd25c075')]:
 p=Path('private/jo/PEMS'+d+'.npz')
 with p.open('rb')as fh:assert hashlib.file_digest(fh,'sha256').hexdigest()==digest
 X=np.load(p)['data'][:,:,0].astype(float)
 for rep in range(3):
  groups=np.random.default_rng(98600+int(d)+100*rep).permutation(X.shape[1])[:X.shape[1]//6*6].reshape(-1,6)
  for g in range(j,len(groups),n):
   ids=groups[g];a=X[:int(.7*len(X)),ids];b=X[int(.8*len(X)):,ids]
   med=np.median(a[:-3],axis=0)
   def code(x):return (x[:-3]>=med)@(1<<np.arange(6))
   def vals(x):return np.column_stack([x[3:],x[3:].sum(1)])
   mu=vals(a).mean(0);sd=vals(a).std(0)
   for t in ([0.,1.]if rep else [0.,.25,.5,.75,1.]):
    weights=np.sqrt([(1-t)/6]*6+[t])
    run(d,g,0,rep,t,code(a),code(b),(vals(a)-mu)/sd*weights,(vals(b)-mu)/sd*weights)
for tag,data in [('open',rows),('blocks',blocks)]:
 with open(f'results/shift/atrium-{tag}{j}.csv','x')as fh:
  z=csv.DictWriter(fh,fieldnames=list(data[0]));z.writeheader();z.writerows(data)
