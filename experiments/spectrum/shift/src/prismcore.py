"""Historical fits, conditional risk for fixed messages and prespecified actions."""
from pathlib import Path
from mpi4py import MPI
import numpy as np, csv,itertools,math,traceback
import loomcore as lo
P=Path('private/prism');R=Path('results/shift');comm=MPI.COMM_WORLD
def table(k):
 with (R/f'prism-{k}.csv').open()as f:return list(csv.DictReader(f))
def encode(seq):return ' '.join(map(str,seq))
def load(z,part='fit'):
 with np.load(P/(z['tag']+z['rep']+'-'+part+'.npz'))as a:return a['X'].astype(float),a['C'],a['T'],a['cost']
def dispatch(run,tags):
 try:
  out=[[] for _ in tags];i=0
  for z in table('panel'):
   X,C,T,_=load(z)
   groups=list(itertools.combinations(range(8),4)) if z['tag']=='tau'else [tuple(C)]
   for j,g in enumerate(groups):
    i+=1
    if (i-1)%comm.size!=comm.rank:continue
    U=np.array(g);V=np.setdiff1d(np.arange(X.shape[1]),U)
    ans=run(z,X,U,V,j,905100+100*int(z['rep'])+j+(z['tag']=='tau')*80000)
    for d,a in zip(out,ans,strict=True):d.extend(a)
  parts=comm.gather(out,root=0)
  if comm.rank==0:
   for k,t in enumerate(tags):
    data=[r for p in parts for r in p[k]];data.sort(key=lambda r:(r['tag'],int(r['rep']),r['fold']))
    with (R/f'prism-{t}.csv').open('x')as f:
     w=csv.DictWriter(f,list(data[0]));w.writeheader();w.writerows(data)
    print(t,len(data),flush=True)
 except BaseException:traceback.print_exc();comm.Abort(1)
def mass(X):
 n,g,d=X.shape
 return (X.sum((0,2))+d)/(d*(n+2))
def shape(X):
 n,g,d=X.shape;F=X.reshape(n,-1)
 K=lo.fit(F,np.ones(g*d),g,'half','split',np.zeros(g,int))['L']
 return K.reshape(g,d,g,d).mean((1,3))
def moments(X):
 return np.cov(X.mean(2).T,bias=True),X.var(2,ddof=1).mean(0)
def pred(K,v,C,T,d,m):
 keep=m>0;A=C[keep]
 W=np.zeros((len(C),len(T)))
 W[keep]=np.linalg.solve(K[np.ix_(A,A)]+np.diag(v[A]*(1/m[keep]-1/d)+1.e-7),K[np.ix_(A,T)])
 return W
def rescale(W,x,y,k):
 # Maxima over every subset of k models and each endpoint in the unit cube.
 l=np.minimum(-x[:,None]*W,(1-x[:,None])*W);u=np.maximum(-x[:,None]*W,(1-x[:,None])*W)
 r=len(x)/k
 a=r*np.sort(l,axis=0)[:k].sum(0);b=r*np.sort(u,axis=0)[-k:].sum(0)
 scale=np.minimum(1.,np.minimum(y/(-a).clip(1.e-12),(1.-y)/b.clip(1.e-12)))
 return W*scale,scale
def alloc(w,M,d):
 a=np.full(len(w),2,int)
 for _ in range(M-2*len(w)):
  j=np.where(a<d,w/(a*(a+1)),-np.inf).argmax()
  a[j]+=1
 assert a.sum()==M and max(a)<=d
 return a
def cvg(X,W,x):
 # B=G^2 times the average across targets of finite-population between-group variance.
 G=len(x);r=X.mean(2)-x
 return G*G*(r[:,:,None]*W).var(1,ddof=1).mean(1)
def quantities(X,W,x):
 n,G,d=X.shape;q=W.shape[1];S=W@W.T/q;nu=X-X.mean(2,keepdims=True)
 A=X.var(2,ddof=1)*np.diag(S)
 Q=(np.einsum('ngj,gh,nhj->n',nu,S,nu)/(d-1))-A.sum(1)
 return A,Q,cvg(X,W,x)
def gains(X,W,B,x,m,plan,reverse):
 n,G,d=X.shape;nu=1/m-1/d
 A,Q,_=quantities(X,W,x)
 A0,_,bet=quantities(X,B,x)
 out=dict(A_shared=nu*Q*G/(G-1),A_ind=nu*Q/(G-1),
  B_even=A@(1/3-1/plan),B_reverse=A@(1/reverse-1/plan),
  D_half=bet/G-nu*A0.sum(1))
 return out
def fit(X,C,T):
 n,g,d=X.shape;G=len(C);assert G==d
 M=3 if d==8 else 2;mu=mass(X);x=mu[C];y=mu[T]
 K=shape(X);_,v=moments(X)
 H=pred(K,v,C,T,d,np.full(G,M));W,a=rescale(H,x,y,G);B,b=rescale(H,x,y,G//2)
 U=pred(K,v,C,T,d,np.full(G,3));D,c=rescale(U,x,y,G)
 pr=alloc(v[C]*(D**2).mean(1),G*3,d)
 ord=np.argsort(v[C]*(D**2).mean(1),kind='stable')
 rev=pr.copy();rev[ord]=np.sort(pr)[::-1]
 return dict(K=K,v=v,mu=mu,x=x,y=y,m=M,W=W,B=B,H=H,D=D,U=U,pr=pr,rev=rev,a=a,b=b,c=c)
def training(z,X,C,T,f,seed):
 h=fit(X,C,T)
 v=gains(X[:,C],h['W'],h['B'],h['x'],h['m'],h['pr'],h['rev'])
 w=gains(X[:,C],h['D'],h['B'],h['x'],h['m'],h['pr'],h['rev'])
 row=dict(tag=z['tag'],rep=z['rep'],fold=f,seed=seed,candidates=encode(C),targets=encode(T),m=h['m'],plan=encode(h['pr']),reverse=encode(h['rev']),
          bounded=h['a'].mean(),coverage=h['b'].mean(),allocated=h['c'].mean(),together=int((2 in C)==(3 in C)))
 for k in v:row[k]=(w if k.startswith('B')else v)[k].mean()
 return [[row]]
if __name__=='__main__':dispatch(training,['pre'])
