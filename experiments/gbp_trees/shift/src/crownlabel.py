"""Calibration on known reference tree. Use multinomial draws, conditional test expectations."""
from prismtree import spins
from crownfit import save
from mpi4py import MPI
from scipy.stats import t
import numpy as np,itertools,time,traceback
comm=MPI.COMM_WORLD
Z=spins(6);Y=spins(2)
corners=list(itertools.product([-1.,1.],repeat=2))+[(0.,0.)]
T=np.stack([Z[:,I].prod(1)for j in (2,3) for I in itertools.combinations(range(6),j)],1)
S=np.stack([Z[:,I].prod(1)for I in [(0,i)for i in range(1,6)]+[(1,2),(3,4),(0,1,2),(0,3,4)]],1)
grid=np.array([.0001,.01,.1,1.,10.,100.,np.inf])
sh=np.arange(5)/4
clock=time.perf_counter_ns
def power(A,p,w=-.5):
 d,u=np.linalg.eigh(A.T@(p[:,None]*A));assert d.min()>1.e-12
 return (u*d**w)@u.T
def init(e,b):
 mu=np.array([.25,-.15])*b
 r=.35*np.sqrt(np.prod(1-mu*mu))+np.prod(mu)
 prior=(1+Y@mu+Y.prod(1)*r)/4
 q=(prior[:,None]*(Y-mu))@np.linalg.inv(((Y-mu).T*prior)@(Y-mu))
 beta=e*np.array([.6,.72,.84,.67,.77,.87])
 prob=prior*np.prod((1+Z[:,None,:]*beta*Y.repeat(3,axis=1)[None,:,:])/2,2)
 p=prob.sum(1);post=prob/p[:,None];m=post@Y;L=np.c_[np.ones(64),Z]
 A=L@np.linalg.inv((L.T*p)@L)@(L.T*p)
 g=A@m
 V,d,U=np.linalg.svd((m-g)*np.sqrt(p[:,None]),full_matrices=False)
 for j in range(2):
  if U[j,np.argmax(abs(U[j]))]<0:U[j]*=-1;V[:,j]*=-1
 F=V/np.sqrt(p[:,None])
 assert np.allclose((F*d)@U,m-g)
 def dev(W):return post-prior+((F*d)@(W-np.eye(2))@U)@q.T
 D=np.stack([dev(np.diag(w))for w in corners])
 a=.95*min(1.,1./np.max(-D/prior))
 M=prior+a*D
 rot=np.array([[0.,1.],[-1.,0.]])
 H=prior+a*dev(rot);w=min(1.,.95/np.max((M[-1]-H)/M[-1]))
 alt=M[-1]+w*(H-M[-1])
 Q=np.concatenate((M,alt[None]),0);g=mu+a*(g-mu);d=a*d
 ref=(F*d)@U
 assert Q.min()>0 and np.max(abs(Q.sum(-1)-1))<1.e-10
 assert np.max(abs(p@Q-prior))<1.e-10
 assert np.max(abs((Z.T*p)@(Q@Y-g)))<1.e-10
 assert np.allclose(Q[3]@Y,g+ref)
 C=T-A@T;C=C@power(C,p)
 X=C@((C.T*p)@F);dx=(p@(X*X))
 P=S-A@S;J=(P.T*p)@F
 assert np.linalg.matrix_rank(J)==2
 V=P@np.linalg.pinv(J).T
 assert np.allclose((V.T*p)@F,np.eye(2))
 feat={'exact2':F,'cubic2':X,'sparse':V}
 dic={'mapExact':F,'mapCubic':X@power(X,p),'allCubic':C,'table':np.diag(1/np.sqrt(p))}
 info=dict(b=b,e=e,a=a,rotate=w,sd1=d[0],sd2=d[1],reference=(d@d)/8,atten1=dx[0],atten2=dx[1],minprob=Q.min(),condition=np.linalg.cond(J),sparsevar=np.sum(p@(V*V)))
 return p,Q,g,U,d,feat,dx,dic,info
def fit(R,N,F):
 M=np.zeros(len(grid))
 def solve(r,n):
  A=F.T@(n[:,None]*F)/n.sum();b=(F.T@r)/n.sum()
  if len(A)==64:
   return b[None]/(np.diag(A)[None,:,None]+grid[:,None,None])
  L,V=np.linalg.eigh(A)
  return V[None]@((V.T@b)[None]/(L[None,:,None]+grid[:,None,None]))
 R0=R.sum(0);N0=N.sum(0)
 for j in range(4):
  pred=F@solve(R0-R[j],N0-N[j])
  M+=np.sum((N[j,:,None]*pred-2*R[j])*pred,(1,2))
 return F@solve(R0,N0)[M.argmin()]
def trial(e,b,case,n,rep,A):
 p,Q,g,U,d,feat,dx,dic,info=A;Q=Q[case]
 rng=np.random.default_rng([106733,int(100*e),b,case,n,rep])
 W=rng.multinomial(n//4,(p[:,None]*Q).ravel(),size=4).reshape(4,len(Z),len(Y))
 N=W.sum(2);R=W@Y-N[:,:,None]*g
 goal=Q@Y;D=goal-g
 base=info['reference'];F=feat['exact2']
 start=clock()
 def store(k,C,num):
  nonlocal start
  us=(clock()-start)/1000
  mse=lambda delta:p@np.square(delta).sum(1)/8
  res=mse(C-D)
  out.append(dict(e=e,b=b,case=case,n=n,rep=rep,method=k,excess=res,relative=res/base,clip=mse(np.clip(C+g,-1,1)-goal),us=us,parameters=num))
  start=clock()
 out=[]
 store('affine',np.zeros_like(g),0);store('reference',(F*d)@U,0)
 h=(F*d)@U
 store('scalar',h*np.clip((R.sum(0)*h).sum()/(n*(d@d)),-1.,1.),1)
 for k,f in feat.items():
  w=np.sum((R.sum(0)@U.T)*f,axis=0)/n
  if k=='cubic2':w/=dx
  store(k,((f if k!='sparse' else F)*np.clip(w,-d,d))@U,2)
 for k in ['exact2','cubic2']:
  f=feat[k];tr=(R@U.T*f).sum(1)
  if k=='cubic2':tr/=dx
  o=tr.sum(0)
  C=f[None]*np.clip((o-tr[:,None,:])/(n*.75),-d,d)
  G=C@U;P0=(N[:,:,None]*G*G).sum();P1=(R*G).sum()
  store(k+'CV',sh[np.argmin(sh*sh*P0-2*sh*P1)]*(f*np.clip(o/n,-d,d))@U,2)
 for tag,f in dic.items():store(tag,fit(R,N,f),2*f.shape[1])
 return out
def summary(v):
 from collections import defaultdict
 ag=defaultdict(list)
 for r in v:
  side='in'if r['case']<5 else 'rot'
  ag[(r['n'],r['method'],side)].append([r[k]for k in ['excess','relative','clip','us']])
  ag[(r['n'],r['method'],'case'+str(r['case']))].append([r[k]for k in ['excess','relative','clip','us']])
 for (n,k,s),a in sorted(ag.items()):
  x,y,z,t=np.array(a).T
  yield dict(n=n,method=k,condition=s,rows=len(x),excess=x.mean(),relative=y.mean(),clip=z.mean(),median_us=np.median(t))
def pairs(v):
 C={}
 for z in v:
  if z['case']==5:continue
  h=z['n'],z['method']
  if h not in C:C[h]=np.empty((2,3,5,96))
  C[h][z['b'],[.35,.65,.9].index(z['e']),z['case'],z['rep']]=z['excess']
 for n,k,l in itertools.product([256,4096,65536,1048576],['exact2','cubic2'],['allCubic','mapCubic','scalar','reference']):
  d=C[n,l]-C[n,k];z=d.mean((0,1,2));m=z.mean();r=t.ppf(1-.025/8,len(z)-1)*z.std(ddof=1)/np.sqrt(len(z))
  yield dict(n=n,method=k,control=l,mean=m,lo=m-r,hi=m+r,wins=(d.mean(3)>0).sum())
if __name__=='__main__':
 try:
  jobs=itertools.product([.35,.65,.90],range(2),range(6),[256,4096,65536,1048576],range(96))
  cache={(e,b):init(e,b) for e in [.35,.65,.90]for b in range(2)}
  data=[z for i,h in enumerate(jobs) if i%comm.size==comm.rank for z in trial(*h,cache[h[:2]])]
  gathered=comm.gather(data,root=0)
  if comm.rank==0:
   v=sum(gathered,[])
   save('labelmodel',[x[-1]for x in cache.values()]);save('labelsum',list(summary(v)));save('labelpairs',list(pairs(v)));save('label',v)
 except BaseException:traceback.print_exc();comm.Abort(1)
