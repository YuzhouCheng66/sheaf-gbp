from whisperwearlib import *
import whispercrossbase as cb
from itertools import product
sh,n=map(int,sys.argv[1:])
rows=[];tests=[]
def onehot(a):
 return np.eye(4)[a].reshape(len(a),-1)
def field(j):
 if j<9:return load(j),8,['rd','sf']
 return cb.load(j-9),cb.active,[cb.src]
def partition(mu,cnt,rng):
 v,t=roots(mu,cnt,rng,12);a=cnt==0
 if a.any():
  q=np.flatnonzero(~a)[np.argmin(((mu[a,None]-mu[None,~a])**2).sum(-1),axis=1)]
  v[:,a]=v[:,q];t[:,a]=t[:,q]
 return v,t
def fithead(ids,k,T,rng):
 cnt,u=counts(ids,T,k)
 idx=np.arange(k)[:,None]//(4**np.arange(round(np.log(k)/np.log(4)))[None])%4
 A=np.column_stack([onehot(idx),np.ones(k)])
 M=linear(A[ids],T,.002)
 v=(u+10*A@M)/(cnt[:,None]+10)
 return partition(v,cnt,rng)
from itertools import combinations
def run(j):
 (X,Y,sets,people),m,labels=field(j);G=(m+1)//2
 b=sets=='tr';T=Y[b]
 W,H=leaf_fit(X,Y,sets,people)if j<9 else cb.leaf_fit(X,Y,sets,people)
 for seed in range(3):
  rng=np.random.default_rng(597+seed)
  V=np.stack([fastkm(z[b],rng)for z in H[:,:m].transpose(1,0,2)])
  state=rng.bit_generator.state
  codes=np.stack([nearest(H[:,i],V[i])for i in range(m)],1)
  start=time.perf_counter()
  Z=onehot(codes[b]);Z-=Z.mean(0)
  A=Z.T@Z/len(Z)+.002*np.eye(4*m);L=Z.T@T/len(T)
  prep=time.perf_counter()-start
  def objective(p):
   k=(4*np.array(p)[:,None]+np.arange(4)).ravel()
   return np.sum(L[k]*np.linalg.solve(A[np.ix_(k,k)],L[k]))
  def choose(name,q):
   if name in ['additive','post']:return list(range(m))
   if name=='quota':return max(product(*(range(i,min(i+2,m))for i in range(0,m,2))),key=objective)
   if name=='pair':
    def err(i):
     h=codes[b,i];y=learned(h,T,4,6)[1]
     return np.mean((T-y[h])**2)
    return [min(range(i,min(m,i+2)),key=err)for i in range(0,m,2)]
   if name=='first':return list(range(q))
   if name=='random':return np.random.default_rng(431+seed).permutation(m)[:q]
   if name in ['strong','weak']:return sorted(range(m),key=lambda i:objective([i]),reverse=name=='strong')[:q]
   if name=='exact':return max(combinations(range(m),q),key=objective)
   sel=[]
   for i in range(q):
    sel.append(max((r for r in range(m)if r not in sel),key=lambda t:objective(sel+[t])))
   return sel
  for mode,q in [(k,G)for k in ['post','additive','pair','quota','greedy']]:
   start=time.perf_counter()
   ix=np.array(sorted(choose(mode,q)))
   select=time.perf_counter()-start+(prep if mode in ['quota','greedy']else 0)
   start=time.perf_counter()
   key0=4**np.arange(q-1,-1,-1)
   many=len(ix)>q
   if many:
    inp=np.pad(codes,((0,0),(0,m%2)))
    pairs=inp[:,::2]*4+inp[:,1::2];tables=[]
    for i in range(G):
     if 2*i+1>=m:tables.append(np.arange(16)//4);continue
     a=pairs[b,i];idx=np.arange(16);ii=idx//4;jj=idx%4
     p,z=learned(a,T,16,6)
     if mode=='additive':
      h=onehot(np.c_[ii,jj]);z=h@linear(h[a],T,.002)
     tables.append(serial(z,p))
    f=np.stack(tables);rr=np.arange(G)
    ids=f[rr,pairs]@key0
   else:
    ids=codes[:,ix]@key0
   rng.bit_generator.state=state
   pred,dig=fithead(ids[b],4**q,T,rng)
   scores=-2*W[ix]@V[ix].transpose(0,2,1);bias=(V[ix]**2).sum(2)
   pack=dig[:G].T@4**np.arange(G-1,-1,-1)
   lookup=np.zeros((4**G,15));lookup[pack]=pred[G-1]
   fit=time.perf_counter()-start
   single=X[-1,ix].copy()
   def decode():
    c=(np.einsum('ij,ijk->ik',single,scores)+bias).argmin(1)
    if many:
     if m%2:c=np.append(c,0)
     c=f[rr,c[::2]*4+c[1::2]]
    return lookup[pack[c@key0]]
   assert np.allclose(decode(),pred[G-1,ids[-1]])
   us=micro(decode,80)
   frac=objective(ix)/objective(list(range(m)))
   for k in range(1,G+1):
    key1=4**np.arange(k-1,-1,-1);msg=dig[:k].T@key1
    lookup=np.zeros((4**k,15));lookup[msg]=pred[k-1]
    assert np.allclose(lookup[msg],pred[k-1])
    Z0=lookup[msg[ids]]
    for name in labels:
     for u in np.unique(people[sets==name]):
      a=(sets==name)&(people==u)
      rows.append(dict(job=j,seed=seed,test=name,person=u,k=k,method=mode,q=q,g=G,choice='-'.join(map(str,ix)),fraction=frac,bits=2*len(ix)+2*q+2*k,select=select,fit=fit,us=us,mse=np.mean((Y[a]-Z0[a])**2)))
for j in range(sh,20,n):run(j)
put('route'+str(sh),rows)
