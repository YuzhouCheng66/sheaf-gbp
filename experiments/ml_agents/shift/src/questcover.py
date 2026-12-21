"""Enumerate concentrated controls. Train-only selections and replay outputs."""
from questcounts import *
import itertools

def run(z):
 if z['tag']!='llm':return [[]]
 b=int(z['rep']);Y0,h=sample(z);C,T,I=h['C'],h['T'],h['I']
 out=[]
 for block in (1,2):
  Y=Y0 if block==1 else np.load(P/f'next{b}-train.npy').astype(float)
  a=mean(Y);A,B,_=sectors(Y,h,old(Y,h));d=np.diag(B)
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
  for n in [2,3,4]:
   plan('spread',np.array([8*g+(j+i)%8 for j,g in enumerate(C)for i in range(n)]))
  for n in (3,4):
   for q in itertools.combinations(C,n):plan('subset',ids(q,8))
  # Test labels cannot affect any designs or fits.
  Z=sample(z,True)[0]if block==1 else np.load(P/f'next{b}-test.npy').astype(float)
  truth=Z[:,I]
  for m,Q,gain,f,f0,W,t,rate,bias in plans:
   x=Z[:,Q];x0=x.sum(1,keepdims=True)
   row=dict(tag='llm',rep=b,block=block,policy=m,k=len(Q),queries=strq(Q),gain=gain)
   for name,y in [('count',f(x)),('level',x0@W+t),('intercept',x0*rate+bias),('corr',f0(x))]:
    assert y.shape==truth.shape and np.isfinite(y).all()
    row[name]=loss(y.clip(0,1),truth)
   out.append(row)
 return [out]
if __name__=='__main__':launch(run,['cover'],True)
