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
def run(j):
 (X,Y,sets,people),m,labels=field(j);G=(m+1)//2
 b=sets=='tr';T=Y[b]
 W,H=leaf_fit(X,Y,sets,people)if j<9 else cb.leaf_fit(X,Y,sets,people)
 key0=4**np.arange(G-1,-1,-1);tuples=np.array(list(product(range(4),repeat=G)))
 for seed in range(3):
  rng=np.random.default_rng(597+seed)
  V=np.stack([fastkm(z[b],rng)for z in H[:,:m].transpose(1,0,2)])
  state=rng.bit_generator.state
  codes=np.stack([nearest(H[:,i],V[i])for i in range(m)],1)
  for variant in range(2):
   order=np.arange(m) if variant==0 else np.random.default_rng(431+seed).permutation(m)
   inp=codes[:,order];inp=np.pad(inp,((0,0),(0,m%2)))
   pairs=inp[:,::2]*4+inp[:,1::2]
   policies=['mean','post','additive','evidence','select','dpca']
   for typ in policies:
    start=time.perf_counter();f=[]
    for i in range(G):
     if 2*i+1>=m:
      f.append(np.arange(16)//4);continue
     a=pairs[b,i];idx=np.arange(16);ii=idx//4;jj=idx%4
     r,s=order[2*i:2*i+2];p,z=learned(a,T,16,6)
     if typ=='mean':z=(V[r,ii]+V[s,jj])/2
     if typ=='additive':
      h=onehot(np.c_[ii,jj]);z=h@linear(h[a],T,.002)
     if typ=='evidence':z=learned(a//4,T,4,6)[1][ii]+learned(a%4,T,4,6)[1][jj]
     if typ=='select':
      y0=learned(a//4,T,4,6)[1];y1=learned(a%4,T,4,6)[1]
      f.append(ii if np.mean((T-y0[a//4])**2)<=np.mean((T-y1[a%4])**2)else jj);continue
     if typ=='dpca':
      opts=[]
      for v in [V[r,ii],V[s,jj]]:
       v=v-v[a].mean(0);t=v@basis(v[a])[:,:1]
       opts.append((np.mean(t[a]**2),t))
      z=max(opts,key=lambda h:h[0])[1]
     f.append(serial(z,p))
    f=np.array(f);h=f[np.arange(G),pairs];ids=h@key0
    rng.bit_generator.state=state
    pred,dig=fithead(ids[b],4**G,T,rng)
    fit=time.perf_counter()-start
    def evaluate(mode,f,ids):
     # Materialize one 2-bit symbol per active link, padded only for writing bytes.
     d=dig[:G,ids].T
     symbols=np.column_stack([codes,f[np.arange(G),pairs],d])
     assert symbols.max()<4
     def roundtrip(a):
      z=np.packbits(np.stack([a>>1,a&1],-1).reshape(len(a),-1),axis=1)
      data=z.tobytes();h=np.frombuffer(data,np.uint8).reshape(z.shape)
      u=np.unpackbits(h,axis=1)[:,:2*a.shape[1]].reshape(*a.shape,2)
      return 2*u[:,:,0]+u[:,:,1]
     assert np.array_equal(roundtrip(symbols),symbols)
     for k in range(1,G+1):
      # decoder table must be single-valued for every joint state sharing a prefix
      J=4**np.arange(k-1,-1,-1);labels0=dig[:k].T@J
      lookup=np.zeros((4**k,15));lookup[labels0]=pred[k-1]
      assert np.allclose(lookup[labels0],pred[k-1])
      Z=lookup[d[:,:k]@J]
      for name in labels:
       for u in np.unique(people[sets==name]):
        a=(sets==name)&(people==u)
        rows.append(dict(job=j,seed=seed,variant=variant,test=name,person=u,k=k,method=mode,bits=m*2+2*G+2*k,fit=fit,mse=np.mean((Y[a]-Z[a])**2)))
    evaluate(typ,f,ids)
    if typ!='post':continue
    # exact coordinate improvement of the empirical cumulative loss for frozen root and decoder
    p=pairs[b];z=f[np.arange(G),p];old=z@key0
    def loss(v):return np.mean((T-pred[:G,v])**2)
    l0=loss(old)
    for epoch in range(4):
     changes=0
     for g in range(G):
      if 2*g+1>=m:continue
      alt=old-z[:,g]*key0[g]
      target=np.zeros((16,4))
      for a in range(4):
       e=np.mean((T-pred[:G,alt+a*key0[g]])**2,axis=(0,2))
       target[:,a]=np.bincount(p[:,g],weights=e,minlength=16)
      best=target.argmin(1)
      improve=target[np.arange(16),f[g]]-target.min(1)>1.e-8
      changes+=sum(improve);f[g,improve]=best[improve]
      z[:,g]=f[g,p[:,g]];old=z@key0
     if changes==0:break
    assert loss(old)<=l0+1e-10
    tests.append(dict(job=j,seed=seed,variant=variant,initial=l0,final=loss(old)))
    ids=f[np.arange(G),pairs]@key0
    evaluate('refine',f,ids)
for j in range(sh,20,n):run(j)
put('pair'+str(sh),rows);put('improve'+str(sh),tests)
