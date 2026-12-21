"""Direct, independently computed conditional drift and next-state audit."""
from lindenrun import *
def audit(tag,j,t,X,C,lam):
 z=lib();T=len(X);R=[]
 S=np.minimum(C[0]/10,1) if C else np.zeros_like(X)
 mu=((X[:,a]-X[:,b])**2+2*lam*(1-abs(S[:,a]-S[:,b]))).mean(0)/(1+2*lam)
 avg=X.mean(0)
 L=np.sqrt(12);eta=np.minimum(1.5,8*np.sqrt(48/L)/np.power(T*np.arange(1,T+1),.25))
 gamma=L*eta/128
 start={'prompt':123,'route':124,'tab':122,'vote':122}[tag]*1000000+1000*j
 h=np.empty((T,48));e=np.empty(T,np.int32);log=np.empty((T,2));J=np.arange(T)
 for draw in range(4):
  g=np.random.default_rng(start+draw)
  idx=g.integers(0,T,T);Y=np.ascontiguousarray(X[idx]);s=np.ascontiguousarray(S[idx]);U=g.random((T,3))
  sec=z.learner(s,lam,Y,T,I,U,3,h,e,log)
  assert sec>0
  v=np.zeros_like(X);v[J,a[e]]=v[J,b[e]]=1
  count=v.cumsum(0)-v
  def history(Z):return (1+(Z*v).cumsum(0)-Z*v)/(2+count)
  B=history(Y);D=history(s)
  x=(h-gamma[:,None]/48)/(1-gamma[:,None])
  for k in sorted(set([0,min(T-2,7),min(T-2,31),min(T-2,127),T-2])):
   p=x[k];C0=A*p[:,None]
   q=np.linalg.qr(C0)[0];Proj=np.eye(48)-q@q.T
   m=((B[k,a]-B[k,b])**2+2*lam*(1-abs(D[k,a]-D[k,b])))/(1+2*lam)
   u=Proj@(p*m);alpha=0
   if abs(u).max()>1.e-10:
    u/=abs(u).max();alpha=min(.2,2*eta[k]*L/abs(u/p).max())
   else:u[:]=0
   assert abs(alpha-log[k,0])<1e-7
   Q=Proj+alpha*np.outer(u,u)
   f=e[k];assert f==np.searchsorted(h[k].cumsum(),U[k,0])
   r=((Y[k,a[f]]-Y[k,b[f]])**2+2*lam*(1-abs(s[k,a[f]]-s[k,b[f]])))/(1+2*lam)
   guess=p*(1+eta[k]*Q[:,f]*p[f]/h[k,f]*(r-1/3))
   diff=abs(x[k+1]-guess).max()
   ref=eta[k]*sum((Proj@(p*mu))**2)
   bonus=eta[k]*alpha*(u@(p*mu))**2
   true=eta[k]*sum((mu*p)@(Q*(p*(mu-1/3)/h[k])[None,:])*h[k])
   err=abs(true-(ref+bonus))
   assert diff<1e-7 and err<1e-9,(diff,err)
   assert np.max(np.abs((p[:,None]*Q).T@A))<1.e-10
   R.append(dict(group=tag,task=t,draw=draw,lam=lam,T=T,k=k,ref=ref,bonus=bonus,true=true,error=err,update=diff,alpha=alpha))
 return R
if __name__=='__main__':
 k,n=map(int,sys.argv[1:]);rows=[]
 for tag in ['tab','prompt','route']:
  for j,t,N,X,C,desc in group(tag,k,n):
   if j%n!=k or (tag=='tab'and len(X)<100):continue
   for lam in ([0.,.25,1.]if tag=='route'else [0.]):rows+=audit(tag,j,t,X,C,lam)
   if tag=='tab':rows+=audit('vote',j,t,(X>=.5).astype(float),None,0.)
 print(k,len(rows),max(r['error']for r in rows),max(r['update']for r in rows))
 save('check'+str(k),rows)
