"""Subadditive upper bounds give cheap proposals and exact pruning for task-only bits."""
from fieldlib import *
idx=int(sys.argv[1]);P=Panel(idx);N=P.all;M=len(P.S);J=P.n
srcs=list(P.tests())
def solve(kind):
 tic=time.perf_counter()
 @functools.lru_cache(None)
 def f(a,m):
  if not m:return 0.
  D=P.T[a][:,P.yc[m]]
  v=np.linalg.eigvalsh(D@D.T if D.shape[1]>D.shape[0] else D.T@D)[-6:]
  return (v[-1]+v.sum())/(2*P.unit)
 ids=[1<<j for j in range(J)]
 if kind=='width':
  for a in range(M):f(a,N)
  return time.perf_counter()-tic,M,0,0,0,0,0
 if kind=='brute':
  Z=np.array([[f(a,m) for a in range(M)]for m in range(N+1)])
  C=Z.max(1);g=C+C[::-1];m=g.argmax()
  return time.perf_counter()-tic,M*N,g[m],m,Z[m].argmax(),Z[N-m].argmax(),0
 L=np.array([[f(a,m)for m in ids]for a in range(M)])
 bound=np.maximum(L[:,None,:],L[None,:,:]).sum(2)
 a,b=np.unravel_index(bound.argmax(),bound.shape)
 m=sum(h for h,j in zip(ids,L[a]>=L[b])if j)
 def reopt(m):
  g,h=[np.array([f(a,x)for a in range(M)]) for x in [m,N-m]]
  return g.max()+h.max(),m,g.argmax(),h.argmax()
 best=reopt(m)
 if kind in ['fast','exact']:
  # reassign once to the two fitted packets then refit all pairs
  def project(a,m):
   if m==0:return np.zeros(J)
   D=P.T[a]
   U=np.linalg.svd(D[:,P.yc[m]],full_matrices=False)[0][:,:6]
   v=(U.T@D)**2
   return np.array([v[:,P.yc[j]].sum()+v[0,P.yc[j]].sum()for j in ids])
  q,m,a,b=best
  mask=sum(h for h,j in zip(ids,project(a,m)>=project(b,N-m))if j)
  if mask!=m:best=max(best,reopt(mask))
 if kind=='exact':
  def branch(j,l,r,w):
   nonlocal best
   x=f(a,l)+f(b,r)
   if x+w<=best[0]+1e-12:return
   if j==J:
    best=(x,l,a,b)
    return
   t=order[j]
   new=w-max(L[a,t],L[b,t])
   branch(j+1,l|ids[t],r,new)
   branch(j+1,l,r|ids[t],new)
  for a in range(M):
   for b in range(a,M):
    w=bound[a,b]
    if w>best[0]+1e-12:
     order=np.argsort(-np.maximum(L[a],L[b]))
     branch(0,0,0,w)
 return time.perf_counter()-tic,f.cache_info().currsize,*best,bound.max()
out=[];err=[]
for kind in ['width','proposal','fast','exact','brute']:
 reps=[solve(kind)for _ in range(3)]
 t,c,g,m,a,b,ub=reps[-1]
 out.append(dict(name=kind,s=np.median([r[0]for r in reps]),evals=c,gain=g,mask=m,a=a,b=b,upper=ub))
 if kind=='width':continue
 for src,u,X,Y in srcs:
  loss=0
  for z,h in [(a,m),(b,N-m)]:
   if h==0:continue
   E,O,d=P.packet(z,h)
   W,_=encode(X[:,P.xc[z]],E,d,6)
   loss+=np.mean([np.mean((W[:,:k]@O[:k]-Y[:,P.yc[h]])**2)for k in widths])*len(P.names[h])/J
  err.append(dict(src=src,id=u,name=kind,int8=loss))
 print(idx,out[-1],flush=True)
assert abs(out[-2]['gain']-out[-1]['gain'])<1e-9
table('fast'+str(idx),out);table('approx'+str(idx),err)
