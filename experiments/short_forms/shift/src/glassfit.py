from glasscore import *
import glasssdt as sdt
def size(a):
 if hasattr(a,'nbytes'):return a.nbytes
 if isinstance(a,(list,tuple)):return sum(size(x) for x in a)
 return 0
def metrics(b,m,policy,A,y,times,X,fn,ft,dt,pt,nbytes,gap=0.,opt=0.):
 p=fn(X);d=p-y
 first,ts=measure(lambda:fn(X[:1]),11);batch,tb=measure(lambda:fn(X),5)
 assert np.isfinite(p).all() and (p>=0).all() and (p<=1).all()
 assert max(abs(first-p[:1]).max(),abs(batch-p).max())<1e-7
 return dict(rep=b,method=m,policy=policy,k=len(A),queries=strq(A),loss=np.square(d).mean(),
  fake=np.square(d.reshape(len(p),-1,10)[:,:,5:]).mean(),error=.5*(1-np.mean(np.sign(p-.5)*(2*y-1))),
  fit_s=ft,design_s=dt,prep_s=pt,single_s=ts,batch_s=tb,bytes=nbytes,
  time_s=times[:,A].clip(max=120.).sum(1).mean(),median_s=np.median(times[:,A].sum(1)),gap=gap,extra=opt)
def frozen(b):
 with (R/'glass-plan.csv').open()as f:return {r['method']:np.fromstring(r['queries'],sep=' ',dtype=int) for r in csv.DictReader(f) if int(r['rep'])==b and r['k']=='8' and r['method']==r['policy']}
def experts(b,t,z):
 Y,mask,_=t;C,T=np.flatnonzero(mask),np.flatnonzero(~mask)
 x=Y.reshape(len(Y),-1);key=np.tile(np.repeat([1.,-1],5),32);A=frozen(b)['pair'];jobs=[]
 for name in ['sdt','flex']:
  M,ft=measure(lambda:sdt.fit(x,key,free=name=='flex'))
  assert M['converged'],(b,name,M['pg'],M['status'])
  (mu,K),mt=measure(lambda:sdt.moments(M),3)
  np.linalg.cholesky(K);H=direct(mu,K)
  (seq,_),dt=measure(lambda:greedy(H,C,T),3)
  for policy,Q in [(name,seq),('pair',A)]:
   cache,pt=measure(lambda:sdt.prepare(M,ids(Q),ids(T)),3)
   finer=sdt.prepare(dict(M,order=105),ids(Q),ids(T))
   jobs.append((name,policy,Q,ft,mt+dt,pt,cache,finer,M['pg']))
 Z,v,times=z;assert np.array_equal(mask,v);target=Z[:,T].reshape(len(Z),-1)
 rows=[]
 for name,policy,Q,ft,dt,pt,cache,finer,pg in jobs:
  X=np.ascontiguousarray(Z[:,Q].reshape(len(Z),-1))
  fn=lambda x:sdt.predict(x,cache)
  gap=abs(fn(X)-sdt.predict(X,finer)).max()
  rows.append(metrics(b,name,policy,Q,target,times,X,fn,ft,dt,pt,size(cache),gap,pg))
 return rows
if __name__=='__main__':
 try:
  if c.rank==0:
   e=sdt.synthetic();print(e,flush=True);assert max(e.values())<1e-4
   for free in [True,False]:
    m=sdt.fit(np.zeros((64,16)),np.tile([1,-1],8),free)
    assert m['converged'];np.linalg.cholesky(sdt.moments(m)[1])
  c.Barrier();launch(experts,'fit')
 except BaseException:traceback.print_exc();c.Abort(1)
