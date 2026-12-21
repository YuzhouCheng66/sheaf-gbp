"""Star and exchangeable finite-population models on two scored human/AI archives."""
from crownagent import *
from crownfit import save
import numpy as np,math
from scipy.special import expit,logit
from scipy.optimize import minimize
from scipy.stats import hypergeom,binom
from collections import defaultdict,Counter
def archive(i):return P/files[i][1]
def dataset(j,s):
 if s=='oa':
  f=archive(j);names=['message_id','parent_id','message_tree_id','labels']
  rows=pq.read_table(f,columns=names,use_threads=False).to_pylist()
  roots={};sons=defaultdict(list);qs={}
  for r in rows:
   u,v,t=r['message_id'],r['parent_id'],r['message_tree_id']
   if v is None:roots[t]=u
   else:sons[v].append(u)
   qs[u]=quality(r)
  out=[]
  for t in sorted(roots):
   k=roots[t];c=sorted([u for u in sons[k]if qs[u]!=None],key=lambda u:digest(('crown021'+u).encode()))
   if qs[k]!=None and len(c)>=3:out.append([qs[u] for u in [k,*c[:3]]])
  u=np.array(out);assert 0<=u.min()and u.max()<=1
  return (u>=.75).astype(int)
 data={}
 for line in archive(j+2).open():
  r=json.loads(line);u=pid(r)
  first=next((a for a in cand(r)if len(a)==7),None)
  if u in data or first is None:continue
  data[u]=[a['rating']for a in first]
 X=np.array(list(data.values()))
 if s=='six':X=X[:,1:]
 return (X>=int(s=='pos')).astype(int)
def tables(A,m,s):
 if s=='oa':
  T=A[:,0];K=A[:,1:].sum(1)
  return np.eye(m+1)[K],np.eye(m+1)[K]*T[:,None]
 d=A.shape[1];K=A.sum(1);j=np.arange(m+1)
 Q=hypergeom.pmf(j,d,K[:,None],m)
 return Q,Q*(K[:,None]-j)/(d-m)
def loss(U,V,pred):
 return np.sum(V-2*V*pred+U*pred**2,axis=1)
def priors(A,m,s):
 t0=time.perf_counter_ns()
 Q,V=tables(A,m,s);N=len(Q)
 w=Q.sum(0);y=V.sum(0);counts=np.arange(m+1)
 u=(.5+y.sum())/(N+1);base=np.full(m+1,u);d=A.shape[1]
 methods=dict(prior=base,cell=(y+.5)/(w+1),empirical=counts/m)
 def affine(w,y):
  x=counts-counts@w/w.sum()
  return y.sum()/w.sum()+x*(x@y)/max(1.e-12,w@(x*x))
 methods['affine']=affine(w,y)
 def fun(b):
  a=b[0]+b[1]*(counts-m/2)
  r=expit(a)*w-y
  return w@np.logaddexp(0,a)-y@a+.5*b[1]**2+5.e-6*b[0]**2,np.array([r.sum()+1.e-5*b[0],r@(counts-m/2)+b[1]])
 sol=minimize(fun,np.array([logit(u),0.]),method='L-BFGS-B',jac=True)
 assert sol.success
 methods['log']=expit(sol.x[0]+sol.x[1]*(counts-m/2))
 if s=='oa':
  a=A[:,0];B=A[:,1:]
  t=((a@B.sum(1)+1)/(3*a.sum()+2),((1-a)@B.sum(1)+1)/(3*(N-a.sum())+2))
  sw=binom.pmf(counts,m,t[0])*u;ww=sw+binom.pmf(counts,m,t[1])*(1-u)
  a1=B[a==1].mean()if a.sum()>0 else 0.
  a0=B[a==0].mean()if a.sum()<N else 0.
  cov=lambda X:(X[:,0]*X[:,1]).mean()-X.mean(0)[0]*X.mean(0)[1]if len(X)>1 else 0.
  dep=np.mean([np.mean([cov(B[a==j][:,[h,k]])for h,k in itertools.combinations(range(3),2)])for j in [0,1]])
 else:
  K=A.sum(1);L=np.arange(d+1);r=np.bincount(K,minlength=d+1)+.5
  H=hypergeom.pmf(counts,d,L[:,None],m)
  methods['finite']=(r@(H*(L[:,None]-counts)/(d-m)))/(r@H)
  t=(K.sum()+.5)/(d*N+1)
  dep=(K*(K-1)).mean()/(d*(d-1))-(K.mean()/d)**2
  rho=np.clip(dep/(t*(1-t)),1.e-7,.999)
  mass=1/rho-1;methods['beta']=(mass*t+counts)/(mass+m)
  # Two latent difficulty levels with smoothed EM, entirely on training questions.
  q=np.array([max(.01,t*.5),min(.99,(1+t)/2)]);r=np.full(2,.5)
  hist=np.bincount(K,minlength=d+1)
  for _ in range(300):
   v=binom.pmf(L[:,None],d,q)*r;post=v/v.sum(1)[:,None];parts=hist@post
   p1=(.5+(hist*L)@post)/(1+d*parts)
   r=(parts+.5)/(N+1)
   if abs(p1-q).max()<1.e-10:q=p1;break
   q=p1
  a=binom.pmf(counts[:,None],m,q)*r;ww=a.sum(1);sw=a@q
 methods['star']=sw/ww;methods['gauss']=affine(ww,sw)
 return {k:v.clip(0,1)for k,v in methods.items()},dep,(time.perf_counter_ns()-t0)/1.e6
def main():
 rows=[];results=[];bench=[]
 for s in ['oa','prm','six','pos']:
  train=dataset(0,s);parts=[3]if s=='oa'else range(1,6)
  print('fitting',s,len(train),flush=True)
  models=defaultdict(list)
  for rep in range(32):
   idx=np.random.default_rng(16427+rep).permutation(len(train))
   for n in ([64,256,len(train)]if not rep else [64,256]):
    for m in parts:
     fs,dep,elapsed=priors(train[idx[:n]],m,s)
     for name,v in fs.items():
      models[n,m,name].append(v)
      rows.append(dict(source=s,n=n,m=m,method=name,rep=rep,dependence=dep,allms=elapsed,prob=' '.join(map(str,v))))
  # First held-out labels for this definition of success.
  test=dataset(1,s)
  for (n,m,name),lst in models.items():
   Q,Y=tables(test,m,s);L=np.stack([loss(Q,Y,pred)for pred in lst])
   assert abs(Q.sum(1)-1).max()<1.e-9
   cal=np.mean([abs((Q*pr-Y).sum()/len(Y)) for pr in lst])
   results.append(dict(source=s,n=n,m=m,method=name,units=len(Y),avg=L.mean(),cal=cal,risk=' '.join(map(str,L.mean(0)))))
  for m in parts:
   idx=np.arange(2048)%(m+1);v=np.arange(m+1,dtype=float);t=[]
   for _ in range(61):
    a=time.perf_counter_ns();q=v[idx];t.append((time.perf_counter_ns()-a)/len(q))
   bench.append(dict(source=s,m=m,bits=math.ceil(math.log2(m+1)),bytes=v.nbytes,ns=np.median(t)))
 save('starmodel',rows);save('starcost',bench);save('star',results)
if __name__=='__main__':main()
