from larchrate import *
from scipy.optimize import linprog
def run(j):
 info,X,d=cached(j);N=len(X);H=min(N//4,1024);M=N-H
 I=sets(12);R,refs=reference(X,d);rows=[]
 active=d>0;A=incidence(I[active]).T;p=d[active];m=len(p);W=A*p;L=W@A.T
 tm=perf_counter();Y,it=grounded(L,A);J=np.diag(p)-W.T@(Y*p);compile=perf_counter()-tm
 B=np.diag(p)-W.T@np.linalg.solve(L,W)
 assert np.max(abs(B-J))<1e-11
 def push(x):
  h=J@x;g=B@x
  if np.max(abs(g))<1e-14:return d.copy(),0.
  q=d.copy();u=-min(h/p);v=-min(g/p)
  q[active]+=.99*h/u
  return q,abs(.99*h/u-.99*g/v).max()
 for tape in range(24):
  seed=(992889+j*100 if j<72 else 4100000+(j-72)*1000)+tape
  gen=np.random.default_rng(seed);idx=gen.permutation(N);x=np.ascontiguousarray(X[idx]);U=gen.uniform(size=(N,3))
  e,r,y=draw2(d,U[:H,0],x[:H],I)
  count=np.bincount(e,minlength=len(d));tot=np.bincount(e,weights=r,minlength=len(d))
  mu=((tot+8*r.mean())/(count+8))[active]
  real=-4*R[idx[H:]].mean(0)
  for name in ['assignment','gaussian','null','cap3']:
   tm=perf_counter();err=0.
   if name=='assignment':
    cost=np.full(len(d),np.inf);cost[active]=-mu;q=assign(cost)
   if name=='gaussian':q,err=push(mu)
   if name=='null':q,err=push(gen.normal(size=m))
   if name=='cap3':
    z=linprog(-mu,A_eq=A,b_eq=np.full(12,1/6),bounds=np.c_[np.zeros(m),3*p],method='highs-ds',options={'threads':1})
    assert z.success
    q=d.copy();q[active]=np.maximum(z.x,0.)
    assert np.max(q-3*d)<1.e-9
   if max(abs(q-d))<1.e-12:q=d.copy()
   b,w=tangent(d,q);prep=perf_counter()-tm
   bal=max(legal(X,v)for v in (q,b))
   assert bal<1.e-8 and err<1.e-8,(j,tape,bal,err)
   rate=min(.5,np.sqrt((1/w-1)/M))
   path=np.empty((M,5))
   sec=call()(x[H:],M,12,I.astype(np.int32),len(d),q,b,U[H:],w,0,rate,r.mean(),path)
   assert sec>=0 and np.all(d[path[:,4].astype(int)]>0)
   delta=-4*(R[idx[H:]]@(q-b))
   gain=(path[:,0]-w)@delta/(4*N);direct=(1-w)*delta.sum()/(4*N)
   assert abs(direct-M*(q-d)@real/(4*N))<1.e-10
   rows.append(dict(**info,draw=tape,method=name,N=N,H=H,**refs,gain=gain,direct=direct,weight=w,rate=rate,align=real@(q-d),prep=prep,sec=sec,build=compile,bal=bal,err=err))
 print(j,'ok',flush=True);return rows
if __name__=='__main__':
 i,n=map(int,sys.argv[1:]);save('direction'+str(i),[r for j in range(i,91,n)for r in run(j)])
