"""Real-data stress test of tree correction under model mismatch. Exact tree probabilities."""
from prismread import *
from glassreg import logistic
from prismtree import spins,sparse_terms
from scipy.sparse.csgraph import minimum_spanning_tree
def structure(X,C,T,slot):
 # Conditional on training rows draw one binary target trial independently per model.
 n,g,d=X.shape;G=len(C);obs=X[:,C,slot]
 majority=((X[:,C].sum(2)-obs)>((d-1)/2)).astype(float)
 H=np.c_[majority,X[:,T].mean(2),obs]
 mean=(H.sum(0)+1)/(n+2);joint=(H.T@H+.5)/(n+2)
 n0=len(mean);edge=np.zeros((g,g));tables={}
 for i in range(n0):
  for j in range(i+1,n0):
   if j>=g and j-g!=i:continue
   a,b,u=mean[i],mean[j],joint[i,j]
   M=np.array([[1-a-b+u,b-u],[a-u,u]])
   assert M.min()>0
   tables[i,j]=M;tables[j,i]=M.T
   if j<g:edge[i,j]=edge[j,i]=np.sum(M*np.log(M/np.outer(M.sum(1),M.sum(0))))
 # Dense Prim. Zero mutual information is allowed.
 adj=[[]for _ in range(n0)];chosen=[0]
 for _ in range(1,g):
  left=np.setdiff1d(np.arange(g),chosen)
  i,j=np.unravel_index(edge[np.ix_(chosen,left)].argmax(),(len(chosen),len(left)))
  a,b=chosen[i],left[j];chosen.append(int(b))
  adj[a].append(int(b));adj[b].append(int(a))
 for i in range(G):adj[i].append(i+g);adj[i+g].append(i)
 # Compress minimal subtree connecting observed leaves for witness selection.
 sub=[list(a)for a in adj]
 for _ in range(g):
  for i in range(g):
   if len(sub[i])==1:
    j=sub[i][0];sub[j].remove(i);sub[i]=[]
 for i in range(g):
  if len(sub[i])==2:
   a,b=sub[i];sub[a].remove(i);sub[b].remove(i);sub[a].append(b);sub[b].append(a);sub[i]=[]
 ids=list(range(g,n0))+[i for i in range(g)if sub[i]]
 graph=[[ids.index(j)for j in sub[i]]for i in ids]
 features=sparse_terms(G,graph,0)
 # Batched sum-product for each leaf configuration. Cached messages for both directions.
 Z=(spins(G)+1)*.5;prior=np.c_[1-mean,mean]
 cache={}
 def marginal(i,skip):
  arr=prior[i][None]
  if i>=g:arr=arr*(Z[:,i-g,None]==np.array([0,1]))
  for j in adj[i]:
   if j==skip:continue
   if (j,i)not in cache:
    L=tables[j,i]/np.outer(prior[j],prior[i])
    cache[j,i]=marginal(j,i)@L
   arr=arr*cache[j,i]
  return arr
 mass0=marginal(0,-1).sum(1)
 assert abs(mass0.sum()-1)<1.e-8 and mass0.min()>0
 Y=np.stack([marginal(i,-1)[:,1]/mass0 for i in range(G,g)],1)
 # Compare matched GaBP from the edge correlations against weighted projection.
 V=mean*(1-mean);sd=np.sqrt(V);Corr=np.eye(n0)
 for i in range(n0):
  stack=[(i,-1)]
  while stack:
   j,u=stack.pop()
   for k in adj[j]:
    if k==u:continue
    Corr[i,k]=Corr[i,j]*(tables[j,k][1,1]-mean[j]*mean[k])/(sd[j]*sd[k])
    stack.append((k,j))
 K=Corr*np.outer(sd,sd)
 W=np.linalg.solve(K[g:,g:],K[g:,G:g]);pgauss=(Z-mean[g:])@W+mean[G:g]
 return Z,Y,mass0,features,pgauss,len(ids)-G
def allmodels(X,C,T,slot,rng,Kbase,irt):
 d=len(C);clock=time.perf_counter;t=clock()
 Z,y,p,F,pg,b=structure(X,C,T,slot)
 t0=clock()-t;v=p[:,None];V=2*Z-1;X0=np.c_[np.ones(len(Z)),V];terms=list(itertools.combinations(range(d),2))+list(itertools.combinations(range(d),3))
 A=np.stack([V[:,j].prod(1) for j in terms],1)
 ix=[terms.index(tuple(sorted(j)))for j in F]
 assert len(ix)==len(set(ix))==d-1+2*b
 def project(X,y):
  return np.linalg.solve(X.T@(v*X),X.T@(v*y))
 M=project(X0,y);base=X0@M;res=y-base
 err=abs(pg-base).max();assert err<1.e-8
 B=A-X0@project(X0,A)
 gram=B.T@(v*B);H=B.T@(v*res)
 def greedy(n):
  G=gram.copy();q=H.copy();J=[]
  for _ in range(n):
   gain=np.square(q).sum(1)/np.diag(G).clip(1.e-13);gain[J]=-1
   a=int(gain.argmax());j=G[:,a]/G[a,a]
   q-=np.outer(j,q[a]);G-=np.outer(j,G[a]);J.append(a)
  return J
 g=greedy(len(ix));opt=clock()-t
 out={}
 def add(n,fn,time1,size,eq):
  yhat=fn(Z);assert np.isfinite(yhat).all()
  risk=(p@((yhat-y)**2)).mean()
  out[n]=fn,time1,size,risk,eq
 def poly(n,J):
  t=clock();B0=np.c_[X0,A[:,J]]
  w=project(B0,y);coef=w[1:];u=w[0]
  m=coef[:d];c=coef[d:];cols=[terms[k]for k in J]
  idx=np.array([list(j)+[d]*(3-len(j)) for j in cols],dtype=int).reshape(-1,3)
  def fn(x):
   a=2*x-1
   if not len(cols):return a@m+u
   t=np.concatenate([a,np.ones((len(a),1))],1)
   return a@m+u+(t[:,idx[:,0]]*t[:,idx[:,1]]*t[:,idx[:,2]])@c
  add(n,fn,(opt if n=='greedy'else t0)+clock()-t,w.nbytes,len(J))
 for nm,J in [('gaussian',[]),('witness',ix),('random',rng.permutation(len(terms))[:len(ix)]),('greedy',g),('cubic',list(range(len(terms))))]:poly(nm,J)
 key=2**np.arange(d-1,-1,-1)
 add('binary',lambda x:y[x.astype(int)@key],t0,y.nbytes,-1)
 assert out['gaussian'][3]+1.e-10>=max(out[m][3]for m in ['witness','random','greedy','cubic'])
 n,h=X.shape[:2];mu=mass(X);v0=moments(X)[1]
 for nm,K in [('empirical',moments(X)[0]),('structured',Kbase)]:
  W=pred(K,v0,C,T,d,np.ones(d));a=mu[T]-mu[C]@W
  add(nm,af(W,a,False),-1,W.nbytes+a.nbytes,0)
 p2,w2=irt
 fn,by=armirt(p2,w2,C,T,np.ones(d))
 add('2pl',fn,-1,by,-1)
 t=clock();w,u,_=logistic(X[:,C,slot],X[:,T].mean(2))
 add('logistic',lambda x:expit(x@w+u),clock()-t,w.nbytes+u.nbytes,-1)
 return out,err,b
def run(z,X,C,T,j,seed):
 rng=np.random.default_rng(seed+170441)
 g=len(C);K=shape(X);irt=logistic2(X)
 runs=[allmodels(X,C,T,s,rng,K,irt) for s in range(g)]
 Z=load(z,'eval')[0];truth=Z[:,T].mean(2)
 data=[];perf=[];track={}
 for s,(out,err,b)in enumerate(runs):
  U=np.ascontiguousarray(Z[:,C,s])
  for m in rng.permutation(list(out)):
   fn,sec,by,risk,k=out[m]
   pred0=fn(U);pred=pred0.clip(0,1);V=truth*(1-truth)
   L=lambda v:((v-truth)**2+V).mean(1)
   if m not in track:track[m]=[]
   track[m].append((L(pred),L(pred0)))
   tim=[]
   for _ in range(9):
    t=time.perf_counter_ns();v=fn(U[:1]).clip(0,1);tim.append((time.perf_counter_ns()-t)/1000.)
   assert abs(v-pred[:1]).max()<1.e-7
   perf.append(dict(tag=z['tag'],rep=z['rep'],fold=j,slot=s,method=m,branches=b,terms=k,modelrisk=risk,params=by,single=np.median(tim),fitms=1000*sec if sec>=0 else '',gap=err))
 for method,values in track.items():
  scores=np.array(values).mean(0)
  if z['tag']=='llm':scores=scores.mean(1,keepdims=True)
  for i,(a,b) in enumerate(scores.T):data.append(dict(tag=z['tag'],rep=z['rep'],fold=j,task=i,method=method,loss=a,raw=b))
 return [data,perf]
if __name__=='__main__':dispatch(run,['field','timing'])
