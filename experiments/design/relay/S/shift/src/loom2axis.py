"""Independent small checks for the separate sensor classes."""
from loom2core import *
from scipy.optimize import linprog
rng=np.random.default_rng(639712)
def axis(b,d,kind,idx):
 # Positive-cost options with arbitrary jumps
 cap=4;z=np.arange(cap+1)[None,:]
 if kind=='nonconcave':V=np.cumsum(np.c_[np.zeros(d,int),rng.integers(0,128,(d,cap))**2],axis=1)
 elif kind=='allornothing':V=(z>=rng.integers(1,cap+1,(d,1)))*rng.integers(1,500,(d,1))
 elif kind=='highcost':
  V=(z>=rng.integers(1,cap+1,(d,1)))*rng.integers(1,500,(d,1));V[:2,:]=0;V[:2,-1]=100000
 n=min(b,d);m=2
 while m**m<n:m+=1
 T=np.zeros((n+1,b+1),dtype=np.int64)
 decisions=[]
 for values in V:
  R=T.copy();J=np.zeros_like(T,dtype=np.int8)
  for c in range(1,cap+1):
   t=T[:-1,:-c]+values[c]
   mask=R[1:,c:]<t
   J[1:,c:][mask]=c
   np.maximum(R[1:,c:],t,out=R[1:,c:])
  T=R;decisions.append(J)
 def arg(k):
  x=np.zeros(d,int);a=k;h=b
  for i in range(d-1,-1,-1):
   j=decisions[i][a,h];x[i]=j;h-=j;a-=int(j>0)
  assert V[np.arange(d),x].sum()==T[k,b] and h>=0
  return x
 P=m+1;plans=np.zeros((P,d),int);sums=np.zeros(P,int)
 for j in range(m):
  x=arg(min(m**(j+1),n))
  x[x*P>b]=0
  parts=np.zeros_like(plans)
  for ii,a in enumerate(np.argsort(-x)):parts[ii%P,a]=x[a]
  assert np.max((parts>0).sum(1))<=m**j
  ix=np.argsort(sums);y=parts[np.argsort(-parts.sum(1))]
  sums[ix]+=y.sum(1);plans[ix]=np.maximum(plans[ix],y)
  assert (sums.max()-sums.min())*P<=b
 plans=np.vstack([plans]+[arg(1<<i) for i in range(m.bit_length()) for _ in range(2)])
 G=np.sort(V[np.arange(d),plans],axis=1)[:,::-1].cumsum(1)[:,:n]
 assert np.all(G.sum(0)>=T[1:,b]) and plans.sum(1).max()<=b
 return dict(kind=kind,idx=idx,budget=b,d=d,m=m,num=len(plans),worst=(G.mean(0)/np.maximum(1,T[1:,b])).min(),slack=(G.sum(0)-T[1:,b]).min(),spent=plans.sum(1).max())
def certificate(q,u,r):
 # Relaxation: let t_j be fractions of budget, z_ij upper bounds on a level's contribution.
 v=np.arange(r);i,j=np.meshgrid(v,v,indexing='ij')
 ratio=(q/u)**(j-i).astype(float);end=(1./u)**(j-i).astype(float)
 A=np.zeros((r*r,r+r*r));A[np.arange(r*r),r+np.arange(r*r)]=1;A[np.arange(r*r),j.ravel()]=-ratio.ravel()
 p=linprog(-np.r_[np.zeros(r),np.ones(r*r)],A_ub=A,b_ub=np.zeros(r*r),A_eq=np.r_[np.ones(r),np.zeros(r*r)][None],b_eq=[1],bounds=[(0,1)]*r+[(0,min(t,1))for t in end.ravel()],method='highs')
 assert p.success and np.min(ratio*p.x[:r],axis=1).min()>=-1e-9
 return dict(q=q,u=u,tiers=r,B=q**(r-1),D=(q**r-1)//(q-1),staticUB=-p.fun,ratioLB=r/(-p.fun))
def walsh():
 # Orthogonality of pair products. Exhaust every mixture at K=1,4 and B=8.
 A=2*np.array(list(itertools.product([0.,1.],repeat=3)))-1
 A=np.c_[np.ones(8),A]
 Z=np.stack([A[:,i]*A[:,j]for i,j in itertools.combinations(range(4),2)],axis=1)
 assert np.all(Z.T@Z==8*np.eye(6)) and np.all(Z.sum(0)==0)
 X=np.vstack([np.tile([1.,0,0,0],(8,1)),A/np.sqrt(2)])/np.sqrt(8)
 subsets=np.array(list(itertools.combinations(range(16),8)));Q=X[subsets]
 eig=np.linalg.eigvalsh(Q.transpose(0,2,1)@Q)[:,::-1]
 F=eig.cumsum(1)[:,[0,3]];p=np.array([2.,1.])/3
 return dict(menu=len(subsets),prior='2/3,1/3',static=(F@p).max(),early=F.max(0)@p,ratio=(F.max(0)@p)/(F@p).max(),bound=4/3)
if __name__=='__main__':
 save('axis',[axis(b,b,t,i)for b in [7,27,64,256]for t in ['nonconcave','allornothing','highcost']for i in range(5)])
 save('finite',[certificate(q,u,r)for q,u in [(16,4),(32,8),(64,8)]for r in [2,3,4,5,6,7]])
 save('walsh',[walsh()])
