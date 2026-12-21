from loom2flag import *
from collections import defaultdict
def run(f):
 data=prep(f);B=16;v=4.;n=1200;rows=[];metrics=defaultdict(list)
 rng=np.random.default_rng(7310+f)
 for j,Z in data.items():
  d=min(16,Z.shape[1]);l,U=eig(Z[:n].T@Z[:n]/n)
  X=Z@U[:,:d]/np.sqrt(l[:d])
  Y=[y/np.sqrt(5*y.shape[1])for g,y in data.items()if g!=j]
  y=np.column_stack(Y)
  T=X[:n].T@y[:n]/n;_,V=eig(T@T.T)
  h0=minimax(np.ones(d),v,B)[0]
  groups=np.split(np.arange(y.shape[1]),np.cumsum([q.shape[1]for q in Y])[:-1])
  clean=np.mean((y[:n]**2).sum(1))-(T*T).sum()
  eps=rng.standard_normal((32,B))*np.sqrt(v)
  for name,h in [('aligned',h0),('reverse',h0[::-1]),('flat',np.full(d,B/d))]:
   A=unit(h,B)@V.T
   L=np.linalg.cholesky(A@A.T+v*np.eye(B))
   D=np.linalg.solve(L,A@T)
   cost=(T*T).sum()-(D*D).sum()
   e,Q=eig(D@D.T)
   P=Q[:,:2]
   dirs=[eig(D[:,g]@D[:,g].T)[1][:,:2]for g in groups]
   obs=X[n:n+32]@A.T+eps
   for wide in [0,1]:
    for separate in [0,1]:
     qs=dirs if wide*separate else [P]*5
     source=np.column_stack(qs) if wide else P
     enc=np.linalg.solve(L.T,source)
     # Collector report z=enc' obs. Each relay incidence selects one block of z.
     restrictions=[np.eye(source.shape[1])[:,2*i:2*i+2] if wide else np.eye(2) for i in range(5)]
     dec=[q.T@D[:,g]for q,g in zip(qs,groups)]
     F=np.column_stack([enc@edge@r for edge,r in zip(restrictions,dec)])
     analytic=np.column_stack([q@r for q,r in zip(qs,dec)])
     assert np.max(abs(L.T@F-analytic))<1.e-8
     loss=((X[n:]@A.T@F-y[n:])**2).sum(1)+v*(F*F).sum()
     train=((X[:n]@A.T@F-y[:n])**2).sum(1).mean()+v*(F*F).sum()
     tail=e[source.shape[1]:].sum()
     extra=((D-analytic)**2).sum()-tail
     assert min(cost,tail,extra)>-1.e-8 and abs(train-(clean+cost+tail+extra))<1.e-8
     # Explicit forward conditional Gaussians. No leaf evidence, upward likelihoods are constant.
     def route(z):
      packets=[(z@edge).copy()for edge in restrictions]
      return np.column_stack([p@r for p,r in zip(packets,dec)])
     raw=obs@enc
     direct=obs@F
     # Precision 2 I and 3 I on the two Gaussian stages.
     mean=np.linalg.solve(2*np.eye(enc.shape[1]),2*raw.T).T
     gaussian=np.column_stack([(np.linalg.solve(3*np.eye(2),3*(mean@edge).T).T)@r for edge,r in zip(restrictions,dec)])
     hop=route(raw)
     err=max(np.max(abs(direct-gaussian)),np.max(abs(direct-hop)))
     assert err<1.e-9
     def bench():
      z=obs@enc
      return route(z)
     times=[]
     for _ in range(21):
      start=clock()
      for t in range(16):bench()
      times.append((clock()-start)*1.e6/(16*len(obs)))
     weights=enc.size+sum(q.size for q in dec)
     rows.append(dict(fold=f,src=j,order=name,wide=wide,separate=separate,clean=clean,acquisition=cost,tail=tail,restrictions=extra,
       train=train,test=loss.mean(),difference=err,slots=2,hops=10+enc.shape[1],unpadded_hops=12+8*wide*separate,
       actual_rank=np.linalg.matrix_rank(analytic,tol=1.e-9),weights=weights,us=np.median(times)))
     metrics[name,wide,separate].append(loss)
 effects=[]
 for name in ['aligned','reverse','flat']:
  def obs(w,s):return np.mean(metrics[name,w,s],0)
  direct=obs(1,0)-obs(1,1)-(obs(0,0)-obs(0,1))
  lo=hi=np.nan
  if f==0:
   ids=np.random.default_rng(75519).integers(40,size=(5000,10,40))+40*np.arange(10)[None,:,None]
   lo,hi=np.quantile(direct[ids].mean(axis=(1,2)),[.025,.975])
  effects.append(dict(fold=f,order=name,narrow_copy=obs(0,0).mean(),narrow_direct=obs(0,1).mean(),wide_copy=obs(1,0).mean(),wide_direct=obs(1,1).mean(),
      delta=direct.mean(),lo=lo,hi=hi))
 return rows,effects
if __name__=='__main__':
 i=int(sys.argv[1]);r,e=run(i)
 save('joint'+str(i),r);save('cross'+str(i),e)
