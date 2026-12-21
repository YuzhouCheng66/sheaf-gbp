from loomcore import *
import portclassic as cl
def setup(g=16,m=10):
 cl.G=g;cl._width=lambda p:m
def adaptive(prob,w,C,T):
 # Three states per candidate: unseen, observed zero, observed one.
 q=5;seq=3**np.arange(q);states=(np.arange(3**q)[:,None]//seq)%3
 G=[];L=[]
 for a,t in zip(C.reshape(-1,q),T.reshape(-1,q)):
  p=prob[:,a].clip(1.e-14,1-1.e-14);y=prob[:,t]
  u=np.exp((states==2)@np.log(p.T)+(states==1)@np.log1p(-p.T))*w
  u/=u.sum(1,keepdims=True);mean=u@p;pred=u@y
  cov=(u@(p[:,:,None]*y[:,None,:]).reshape(len(w),-1)).reshape(len(u),q,q)-mean[:,:,None]*pred[:,None,:]
  gain=np.sum(cov**2,2)/np.maximum(mean*(1-mean),1.e-15);gain[states!=0]=-np.inf
  G.append(gain);L.append(pred)
 return np.stack(G),np.stack(L),seq
def online(cache,X,k):
 G,L,seq=cache;n=len(X);q=len(seq);states=np.zeros((n,len(G)),int);idx=np.arange(n)
 history=np.empty((n,k),int);groups=np.arange(len(G))
 for t in range(k):
  score=G[groups,states].reshape(n,-1)
  j=score.argmax(1);history[:,t]=j;states[idx,j//q]+=seq[j%q]*(1+X[idx,j].astype(int))
 return L[groups,states].reshape(n,-1),history
def expert(b):
 Y=bits(train[b,:64]);C,T=np.flatnonzero(mask[b]),np.flatnonzero(~mask[b]);k=40
 (prob,w,nit),ft=measure(lambda:cl.irt(Y,key))
 A,dt=measure(lambda:cl.irtdesign(prob,w,C,T,k)[k])
 jobs=[]
 for p,Q in [('irt',A),('split',orders[b])]:
  cache,pt=measure(lambda:cl.lut(prob,w,Q,T),3)
  jobs.append((p,Q,cache,pt))
 table,td=measure(lambda:adaptive(prob,w,C,T),3)
 Z=bits(test[b]);out=[]
 def add(m,p,Q,cache,dt,pt,call):
  X=np.ascontiguousarray(Z[:,Q]);(v,J),bt=measure(lambda:call(X),7);(u,I),st=measure(lambda:call(X[:1]),15)
  assert abs(u-v[:1]).max()<1.e-7
  variation=1;check=0.
  if J is not None:
   assert np.all(np.diff(np.sort(J,1),axis=1)>0) and np.array_equal(I,J[:1])
   variation=len(np.unique(J,axis=0))
   for i in range(3):
    V=C[J[i]];B,h=cl.lut(prob,w,V,T)
    check=max(check,abs(cl.infer('irt',Z[i:i+1,V],B,h)-v[i]).max())
   assert check<1.e-8
  out.append(metric(b,m,p,k,Q if J is None else [],Z[:,T],v,ft,dt,pt,st,bt,sum(z.nbytes for z in cache),check,nit,variation))
 for p,Q,cache,pt in jobs:add('irt',p,Q,cache,dt if p=='irt'else 0.,pt,lambda x:(cl.infer('irt',x,*cache),None))
 add('adaptive','adaptive',C,table,td,0.,lambda x:online(table,x,k))
 return out
if __name__=='__main__':
 from loomscore import metric
 setup()
 train,_,mask,key=panel();orders=planmap();test=panel('eval')[0]
 collect('irt',range(len(train)),expert)
