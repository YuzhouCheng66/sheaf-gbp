"""Enumerate concentrated controls. Train-only selections and replay outputs."""
from questcounts import *
import itertools

def run(z):
 if z['tag']!='llm':return [[],[]]
 b=int(z['rep']);_,h=sample(z);C,T,I=h['C'],h['T'],h['I']
 out=[]
 for block in [3]:
  Y=np.load(P/f'third{b}-train.npy').astype(float)
  a=mean(Y);K=old(Y,h);A,B,_=sectors(Y,h,K);d=np.diag(B)
  V=np.cov(Y[:,h['J']].T);j=np.arange(64)//8
  cross=V[j[:,None]!=j].mean()
  same=V[(j[:,None]==j)&~np.eye(64,dtype=bool)].mean()
  v,u,e=np.maximum([cross,same-cross,np.diag(V).mean()-same],0)
  H=Y.reshape(len(Y),15,8).mean(2)
  J=np.cov(H.T)+np.eye(15)*1.e-6;s=np.sqrt(np.diag(J))
  corr=J/np.outer(s,s)
  r=corr[~np.eye(15,dtype=bool)].mean()
  As=8*((1-r)*np.eye(15)+r)*np.outer(s,s)
  plans=[]
  def plan(m,Q):
   g=np.unique(Q//8);l=len(g);n=len(Q)//l
   assert len(Q)==l*n
   L=sub(A,g,g)/8+np.diag(d[g]*(1./n-1./8))
   D=sub(A,T,g)/8
   gain=8*np.trace(D@np.linalg.solve(L,D.T))
   f=countfit(A,d,Q,T,a)[0];f0=countfit(As,d,Q,T,a)[0]
   W,t=linfit(Y[:,Q].sum(1,keepdims=True),Y[:,I])
   rate=v/(v*len(Q)+e+n*u+1.e-14)
   bias=a[I]-a[Q].sum()*rate
   plans.append((m,Q,gain,f,f0,W,t,rate,bias))
  for n in [2,3]:
   plan('spread',np.array([8*g+(j+i)%8 for j,g in enumerate(C)for i in range(n)]))
  for n in (4,7):
   for q in itertools.combinations(C,n):plan('subset',ids(q,8))
  checkrows=[dict(tag='llm',rep=b,policy=m,k=len(Q),queries=strq(Q),gain=gain,v=cross,u=same-cross,e=np.diag(V).mean()-same)
   for m,Q,gain,*_ in plans]
  if sys.argv[-1]=='pre':return [checkrows]
  lock=[a for a in table('boundplan')if int(a['rep'])==b]
  assert len(lock)==len(checkrows)
  for x,y in zip(checkrows,lock):
   assert all(abs(x[k]-float(y[k]))<1.e-9 if k in ['gain','v','u','e']else str(x[k])==y[k]for k in x)
  J=plans[1][1];assert len(J)==24
  def triple(j):return np.array([8*g+(t+i+j)%8 for t,g in enumerate(C)for i in range(3)])
  def counts(j):return Y[:,triple(j)].reshape(64,8,3).sum(2)
  X=np.concatenate([counts(j)for j in range(8)],0)
  y=np.tile(Y[:,I],(8,1))
  # CV splits by question, all 8 cyclic shifts from the same question stay together (64 divisible by 4).
  assert np.array_equal(np.arange(512)%4,np.tile(np.arange(64)%4,8))
  controls={}
  for l,xt,yt in [('ridge',X[:64],y[:64]),('aug',X,y),('augpool',X,y.reshape(len(y),7,8).mean(2))]:
   w0,t0=cv(xt,yt)[:2]
   if l=='augpool':
    w0=np.repeat(w0,8,axis=1)
    t0=y.mean(0)-xt.mean(0)@w0
   controls[l]=(J,lambda x,w0=w0,t0=t0:x.reshape(len(x),8,3).sum(2)@w0+t0)
  fac=pmf(Y,h,b)['L'];F=design(fac,h,True)
  for name,H0,Q in [('original',K,J),('pmf',fac,J),('pmffree24',fac,F[:24]),('pmffree32',fac,F)]:
   w0,t0=sloped(H0,Q,I,a)
   if name=='original':fn=lambda x,w0=w0,t0=t0:x@w0+t0
   else:fn=calibration(Y,Q,I,np.ones(Y.shape[1]),'mean',w0,t0)[0]
   controls[name]=(Q,fn)
  Z=np.load(P/f'third{b}-test.npy').astype(float);truth=Z[:,I]
  details=[]
  for m,Q,gain,f,f0,W,t,rate,bias in plans:
   x=Z[:,Q];x0=x.sum(1,keepdims=True)
   row=dict(tag='llm',rep=b,policy=m,k=len(Q),queries=strq(Q),gain=gain)
   for name,y in [('count',f(x)),('level',x0@W+t),('intercept',x0*rate+bias),('corr',f0(x))]:
    assert y.shape==truth.shape and np.isfinite(y).all()
    row[name]=loss(y.clip(0,1),truth)
    row['raw_'+name]=loss(y,truth)
   out.append(row)
  for m,(Q,fn)in controls.items():
   pred=fn(Z[:,Q]).clip(0,1)
   assert pred.shape==truth.shape and np.isfinite(pred).all()
   details.append(dict(tag='llm',rep=b,method=m,k=len(Q),queries=strq(Q),brier=loss(pred,truth)))
 return [out,details]
if __name__=='__main__':launch(run,['boundplan']if sys.argv[-1]=='pre'else ['bound','boundother'],True)
