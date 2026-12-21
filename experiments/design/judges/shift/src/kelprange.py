from kelpnv import *
from kelpruns import Design,prism
import clarabel as cb,scipy.sparse as sp
from time import perf_counter
def features(x,K):
 h=K*(x+1)/2
 return np.maximum(0.,1-np.abs(h[:,:,None]-np.arange(1,K+1)))
def bounded(d,x,X,K,mode='joint',alpha=.02):
 t0=perf_counter()
 A=features(x,K);Z=features(X,K)
 n=d.n;m=len(d.u)
 # local variables p, t and two contributions at K-1 interior knots each, epigraph bound
 q=2*K+1;D=m*q
 I=np.eye(q);p=I[0];t=I[1];l=I[-1]
 grid=np.arange(1,K+1)/K
 L=np.vstack([I[2:K+1],t]);V=np.vstack([I[K+1:2*K],p-t])
 ctr=np.vstack([L,V])-np.outer(np.tile(grid,2)/2,p)
 constraints=sp.lil_matrix((n*(1+K),D));rhs=np.tile(np.r_[2.,grid]/n,n)
 half=[p,t,p-t]
 for B in [L,V]:
  half.extend(B[:-1]);half.extend(B[-1]-B[:-1])
 surplus=np.array(half)
 blocks=[];cone=[]
 for h,(i,j)in enumerate(d.ij):
  span=slice(h*q,(h+1)*q)
  constraints[(1+K)*i:(1+K)*(i+1),span]=np.vstack([p,L])
  constraints[(1+K)*j:(1+K)*(j+1),span]=np.vstack([p,V])
  # empirical squared deviation to full score + ridge
  E=A[:,i]@L+A[:,j]@V-np.outer((x.mean(1)+1)/2,p)
  H=E.T@E/len(E)+alpha*ctr.T@ctr
  v,U=np.linalg.eigh(H)
  root=np.sqrt(np.maximum(v,0))[:,None]*U.T
  blocks.append(np.vstack([p+l,p-l,2*root]))
  cone.append(cb.SecondOrderConeT(q+2))
 # Last node endpoint constraint follows by summing degrees.
 eq=constraints.tocsc()[:-1];rhs=rhs[:-1]
 pos=np.tile(np.r_[.001/m,np.zeros(len(surplus)-1)],m)
 if mode!='joint':
  if mode=='uniform':fixed=d.u
  else:fixed=.999*d.assign(d.local.sum((1,2))*.25+(d.m[d.ij].mean(1)-d.m.mean())**2)+.001*d.u
  # Fixed p implies exposure equations.
  mask=np.ones(len(rhs),bool);mask[::K+1]=False
  eq=sp.vstack([eq[mask],sp.kron(sp.eye(m),p)])
  rhs=np.r_[rhs[mask],fixed];pos[:]=0.
 def diag(B):return sp.block_diag(B,format='csc')
 mat=sp.vstack([eq,-sp.kron(sp.eye(m),surplus),-diag(blocks)],format='csc')
 rhs0=np.r_[rhs,-pos,np.zeros(m*(q+2))]
 settings=cb.DefaultSettings();settings.verbose=False;settings.max_iter=180
 settings.tol_gap_abs=settings.tol_feas=settings.tol_gap_rel=1.e-9
 if hasattr(settings,'max_threads'):settings.max_threads=1
 problem=cb.DefaultSolver(sp.csc_matrix((D,D)),np.tile(l,m),mat,rhs0,[cb.ZeroConeT(len(rhs)),cb.NonnegativeConeT(len(pos))]+cone,settings)
 fit=problem.solve()
 if str(fit.status) not in ('Solved','AlmostSolved'):raise ValueError(str(fit.status))
 time0=perf_counter()-t0
 theta=np.array(fit.x).reshape(m,q);probs=theta[:,0]
 assert probs.min()>0
 lft=theta@L.T/probs[:,None];rt=theta@V.T/probs[:,None]
 bd=max(0.,-lft.min(),-rt.min(),(lft-lft[:,[-1]]).max(),(rt-rt[:,[-1]]).max())
 err=max(abs(constraints@theta.ravel()-np.tile(np.r_[2.,grid]/n,n)).max(),abs(probs.sum()-1))
 assert err<1.e-6 and bd<1.e-3,(err,bd)
 a,b=d.ij.T
 F=np.einsum('nei,ei->ne',Z[:,a,:],lft)+np.einsum('nei,ei->ne',Z[:,b,:],rt)
 return probs,F*2-1,dict(fitms=time0*1.e3,obj=fit.obj_val,gap=abs(fit.obj_val-fit.obj_val_dual),feas=err,bound=bd,status=str(fit.status),degree=sum(probs>1.2*.001/m))
def boxdata(a,b,data,K):
 (x,y,g,_),(X,Y,G,_)=data
 d=Design(x);vals=X[:,d.ij].mean(2);target=X.mean(1)
 out=[]
 def record(name,p,z,inf):
  bias=abs(z@p-target).max()
  assert bias<1e-5
  err=((z-target[:,None])**2)@p
  out.append(dict(a=a,b=b,n=len(x),N=len(X),judges=x.shape[1],K=K,method=name,mse=err.mean(),top=abs(z).max(),bias=bias,**inf))
 match=d.assign(d.local.sum((1,2))*.25+(d.m[d.ij].mean(1)-d.m.mean())**2)
 for mode in ['uniform','fixed','joint']:
  p,F,info=bounded(d,x,X,K,mode)
  record(mode,p,F,info);record(mode+'plain',p,vals,info)
  if mode=='fixed':record('oracleSchedule',match,vals,info)
 return out
if __name__=='__main__':
 j,N=map(int,sys.argv[1:3]);verify();out=[]
 for i,(a,b)in enumerate(jobs()):
  if i%N==j:out.extend(boxdata(a,b,pairdata(a,b),4))
 data=panels()
 for i,b in enumerate(sorted(data)):
  if i%N==j:out.extend(boxdata('nv',b,bundle(data,b),4))
 for h,z in enumerate(csv.DictReader(open(R/'prism-panel.csv'))):
  if h%N==j:out.extend(boxdata(z['tag'],z['name'],prism(z),int(z['d'])))
 put('range'+str(j),out)
