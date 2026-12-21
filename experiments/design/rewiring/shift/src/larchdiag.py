from larchexternal import *
def cached(j):
 if j<72:
  z,x=restore(j);return dict(j=j,source=z['source'],task=z['task']),x,meta(12,2,z['law'])
 k=j-72
 with open(O/('larch-test%d.csv'%(k%10)))as f:r=next(r for r in csv.DictReader(f)if int(r['k'])==k)
 p=store/('ext%d.npy'%k);assert digest(p)==r['sha']
 x=np.load(p)
 I=sets(12)//3;u=(I[:,0]!=I[:,1]).astype(float)
 return dict(j=j,source=r['source'],task=r['task']),x,u/u.sum() if k<12 else meta(12,2,'views')
def grounded(L,B):
 d=np.diag(L)[:-1];Z=L[:-1,:-1]-np.diag(d);H=np.c_[B[:-1],L[:-1,-1]]
 P=np.zeros_like(Z);R=np.zeros((*Z.shape,H.shape[1]))
 for s in range(1000):
  a=d[:,None]+P.sum(0)[:,None]-P.T
  assert a.min()>0
  b=H[:,None]+R.sum(0)[:,None]-R.transpose(1,0,2)
  W=-Z/a;T=Z*W;U=W[:,:,None]*b
  err=max(np.abs(T-P).max(),np.abs(U-R).max());P,R=T,U
  if err<2e-14:break
 assert s<999
 Y=(H+R.sum(0))/(d+P.sum(0))[:,None]
 u=Y[:,-1];X=Y[:,:-1];c=L[-1,:-1]
 z=(B[-1]-c@X)/(L[-1,-1]-c@u)
 return np.vstack([X-u[:,None]*z,z]),s+1
def diag(j):
 a,x,d=cached(j);I=sets(12);ok=d>0;I=I[ok];p=d[ok];m=len(p)
 A=incidence(I).T;W=A*p;L=W@A.T
 def clock(f,n):
  f();S=[]
  for _ in range(n):
   t=perf_counter();v=f();S.append(perf_counter()-t)
  return v,float(np.median(S))
 (Y,it),sec=clock(lambda:grounded(L,A),5)
 B,ds=clock(lambda:np.linalg.solve(L,A),20)
 M=A.T@Y;F=np.eye(m)-p[:,None]*M;J=F*p
 e=np.max(np.abs(Y-B))
 tau=1/M.max()
 Q=p[:,None]+tau*F
 assert Q.min()>-1e-9 and np.max(abs(A@Q-1/6))<1e-9 and e<1e-8
 mu=((x[:,I[:,0]]-x[:,I[:,1]])**2).mean(0)
 h=mu@J@mu
 resid=mu-A.T@np.linalg.lstsq(A.T*np.sqrt(p[:,None]),mu*np.sqrt(p),rcond=None)[0]
 gain=mu@((Q-p[:,None])@(p*mu))/4
 assert abs(h-p@(resid**2))<1e-12 and abs(gain-tau*h/4)<1e-12
 return dict(**a,m=m,rank=np.linalg.matrix_rank(J,tol=1e-9),mu=mu@p,signal=h,gain=gain,eta=tau,err=e,bal=np.max(abs(A@Q-1/6)),psd=np.linalg.eigvalsh(J).min(),iter=it,gbp=sec,dense=ds)
if __name__=='__main__':
 i,n=map(int,sys.argv[1:]);save('diag'+str(i),[diag(j)for j in range(i,91,n)])
