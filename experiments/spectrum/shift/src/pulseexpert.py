"""Targeted active PMF, 2PL, two-factor logistic posterior and discriminative controls."""
from pulsesc import *
from glassreg import logistic
import glasssdt as sdt
import portclassic as classic
import glassactive as pm
from scipy.special import softmax
from glasscat import train as train_cat
def pmf(Y,h,b):
 # Evaluate penalties on untouched rows and random complementary forms in training.
 S=h['C'];I=h['I'];d=h['d'];rng=np.random.default_rng(654961+b)
 def mk(f,l):
  mu,V,s,scale=f;lam=l*scale
  W=V*np.sqrt((s-lam).clip(0))
  return direct(mu,W@W.T+np.eye(len(V))*lam,d)
 risk=np.zeros(len(pm.GRID))
 for f in range(4):
  v=np.arange(64)//16==f;p=pm.spectrum(Y[~v]);Z=Y[v]
  for Q in rng.permutation(S).reshape(2,-1):
   for j,l in enumerate(pm.GRID):
    B,t=affine(mk(p,l),h,Q)
    risk[j]+=loss(Z[:,I],Z[:,ids(Q,d)]@B+t)
 return mk(pm.spectrum(Y),pm.GRID[risk.argmin()])
def two(Y,h):
 classic.G=1;classic._width=lambda p:p
 p,w,n=classic.irt(Y,h['key']);mu=w@p;V=p-mu
 K=V.T@(w[:,None]*V);np.fill_diagonal(K,mu*(1-mu))
 return direct(mu,K,h['d']),p,w
def run(tag,b,n):
 Y,h=query(tag,b,n);Z=test(tag,b);d=h['d'];I=h['I'];y=Z[:,I]
 plan=plans()[tag,b,n];A=np.fromstring(plan['queries'],sep=' ',dtype=int)
 base=dict(rep=b,tag=tag,n=n);rows=[]
 def inputs(Q):return np.ascontiguousarray(Z[:,ids(Q,d)])
 for m in ['pmf','2pl','sdt']:
  begin=clock();extra=''
  if m=='pmf':M=pmf(Y,h,b)
  if m=='2pl':M,p,w=two(Y,h)
  if m=='sdt':
   model0=sdt.fit(Y,h['key'],free=True)
   assert model0['converged']
   M=direct(*sdt.moments(model0),d);extra=model0['pg']
  train_s=clock()-begin
  Q,ts=measure(lambda:select(M,h),3)
  for pol,F in [('own',Q),('same',A)]:
   begin=clock();J=ids(F,d);x=inputs(F)
   if m=='pmf':
    B,t=affine(M,h,F);size=t.nbytes+B.nbytes
    fn=lambda z:(z@B+t).clip(0,1)
   elif m=='2pl':
    a=p[:,J].clip(1.e-14,1-1.e-14);b0=np.log(w)+np.log1p(-a).sum(1)
    L=np.log(a/(1-a)).T.copy();V=p[:,I].copy()
    size=L.nbytes+V.nbytes+b0.nbytes
    fn=lambda z:softmax(z@L+b0,axis=1)@V
   else:
    cache=sdt.prepare(model0,J,I);size=sum(v.nbytes for v in cache)
    fn=lambda z:sdt.predict(z,cache)
   ft=clock()-begin+train_s+(ts if pol=='own'else 0.)
   rows.append(record(base,m,F,fn,ft,size,len(J),x,y,h['key'][I],extra,pol))
 x=inputs(A);S=ids(A,d);X=np.ascontiguousarray(Y[:,S]);u=Y[:,I]
 (W,a,j),ft=measure(lambda:logistic(X,u))
 rows.append(record(base,'logit',A,lambda z:expit(z@W+a),ft,W.nbytes+a.nbytes,len(S),x,y,h['key'][I],j,'same'))
 (fn,flat),ft=measure(lambda:train_cat(X,u,b))
 rows.append(record(base,'cat',A,fn,ft,'',len(S),x,y,h['key'][I],flat,'same',3))
 return rows
if __name__=='__main__':launch('expert',run)
