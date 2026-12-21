"""Small falsification checks with no fitted data. Use from relay/."""
from loom2core import *
from scipy.optimize import brentq
from scipy.linalg import block_diag
from scipy.optimize import linprog
rng=np.random.default_rng(38867)
def kappa(k):
 t=np.diff(np.log(k))/4
 return 1+np.tanh(t).sum()
def ramp(k,p):
 k=np.asarray(k)
 R=np.minimum.outer(k,k)*p[None,:]
 return R/R.sum(1)[:,None]
def optimal(k):
 Z=np.sqrt(np.minimum.outer(k,k)/np.maximum.outer(k,k))
 w=np.linalg.solve(Z,np.ones(len(k)))/np.sqrt(k)
 return w/w.sum()
def envelope(R,m):
 return max(R[list(c)].max(0).sum()for c in itertools.combinations(range(len(R)),m))
def bestcode(R,m):
 return max((R@np.eye(m)[list(s)]).max(0).sum()for s in itertools.product(range(m),repeat=len(R)))
def grid():
 rows=[]
 for ks in [[1,2],[1,2,3,4,5],[1,4,7,16,48],[2,3,5,15,24,39]]:
  k=np.array(ks);pi=optimal(k);R=ramp(k,pi)
  assert abs(R.max(0).sum()-kappa(k))<1e-11
  for m in range(1,len(k)+1):
   kk=max(kappa(np.array(c)) for c in itertools.combinations(k,m))
   for n in range(6):
    p=pi if n==0 else rng.dirichlet(np.ones(len(k)))
    R=ramp(k,p);value=envelope(R,m)
    brute=bestcode(R,m) if m**len(k)<50000 else np.nan
    assert (np.isnan(brute) or abs(value-brute)<1.e-10) and value<kk+1.e-10
    rows.append(dict(k=vstr(k),size=m,trial=n,achieved=value,brute=brute,bound=kk))
 return rows
def sensors(ks,B):
 k=np.array(ks);d=k.max();p=optimal(k);m=len(k);c=.5
 b=np.minimum.outer(k,k)@p;l=c/b
 load=[];res=[];smallest=1
 for j in k:
  q=np.linalg.qr(np.vander(np.linspace(-1,1,B),B,increasing=True))[0]
  U=q[:,B-j:];N=q[:,:B-j]
  load.append(np.pad(U,((0,0),(0,d-j))));res.append(N@N.T)
  for n in range(1,B-j+1):
   for ids in itertools.combinations(range(B),n):
    smallest=min(smallest,np.linalg.svd(N[list(ids)],compute_uv=False).min())
 delta=min(c,p[-1]*np.min(l-np.r_[l[1:],0]))
 scale=np.sqrt(1.05*B/delta)/smallest
 W=np.vstack([u*np.sqrt(v)for u,v in zip(load,l)])
 A=np.block([[u@v.T*np.sqrt(min(x,y)/max(x,y))for v,y in zip(load,l)]for u,x in zip(load,l)])
 mix=np.array(list(itertools.combinations(range(m*B),B)))
 pure=np.all(mix//B==(mix[:,0]//B)[:,None],axis=1)
 rows=[]
 for M in [.05,1.,scale]:
  K=A+M**2*block_diag(*res)
  S=K[mix[:,:,None],mix[:,None,:]]
  D=W[mix];H=D.transpose(0,2,1)@np.linalg.solve(S,D)
  F=np.linalg.eigvalsh(H)[:,::-1].cumsum(1)[:,k-1]
  L=(F@p).max();ramp0=ramp(k,p)
  for name,Q in [('full',np.eye(m)),('lagged',.6*np.eye(m)+.4*p),('binary',np.eye(2)[(k>np.median(k)).astype(int)]),('none',np.ones((m,1)))]:
   val=((F*p)@Q).max(0).sum()/L
   h=(ramp0@Q).max(0).sum()
   assert val<h+5.e-7 and (M!=scale or abs(h-val)<5.e-7)
   rows.append(dict(k=vstr(k),B=B,menu=len(mix),M=M,threshold=scale,static=L,best_mix=(F[~pure]@p).max(),
        channel=name,ratio=val,bound=h,max_dev=np.max(abs(F[pure]*p/c-ramp0))))
 return rows
def symmetric(B,D,v):
 N=min(B,D);i=np.arange(1,N+1)
 n=B//i;t=B%i
 f=lambda n:n/(v+n)
 e=(i-t)*f(n)+t*f(n+1)
 c=np.diff(np.r_[0,e])
 def h(z):
  b=v*z/(1-z);a=b%1
  return b+a*(1-a)/(v+b)
 alpha=brentq(lambda a:np.sum(h(a*c))-B,.0001,1)
 opt=np.nan
 if B<=9:
  from loom2menu import integer
  a=integer(D,B,B,1)
  a=np.unique(np.sort(a,axis=1)[:,::-1],axis=0)
  F=f(a.astype(float)).cumsum(1)[:,:N]
  assert np.max(abs(F.max(0)-e))<1.e-9
  # Choose adversarial probabilities proportional to p_i e_i
  r=linprog(c=np.r_[np.zeros(N),1],A_ub=np.column_stack((F/e,-np.ones(len(F)))),b_ub=np.zeros(len(F)),
      A_eq=[np.r_[np.ones(N),0]],b_eq=[1],bounds=(0,None),method='highs')
  assert r.success and abs(r.fun-alpha)<2.e-7,(r.message,alpha,r.fun)
  opt=r.fun
 return dict(B=B,D=D,v=v,alpha=alpha,lp=opt,ratio=1/alpha,arbitrary=kappa(i))
if __name__=='__main__':
 save('gridcert',grid())
 save('sensors',sum([sensors(k,b)for k,b in [([1,2],2),([1,2,3],3),([1,2,4],4),([1,2,3,4,5],5),([1,3,5],6)]],[]))
 cert=[symmetric(b,d,v)for b in range(2,9) for d in [2,3,4,6,8]for v in [.1,1,np.sqrt(2),2,7,100]]
 cert+=[symmetric(m*m,m*m,m)for m in [4,8,16,32,64,128,256,512,1024]]
 a=brentq(lambda s:s*np.arctanh(s)-1,.1,.99)**2
 assert all(r['alpha']>a-1.e-10 for r in cert)
 save('integer',cert)
