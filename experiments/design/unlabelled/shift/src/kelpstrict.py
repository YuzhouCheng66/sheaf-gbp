from kelpnv import *
from kelpruns import Design,prism
import clarabel as cb,scipy.sparse as sp
from time import perf_counter
def features(x,K):
 h=K*(x+1)/2
 return np.maximum(0.,1-np.abs(h[:,:,None]-np.arange(1,K+1)))
def bounded(d,x,X,K,mode='joint',alpha=.02,mono=False):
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
 if mono:
  for B in [L,V]:half.extend(np.diff(B,axis=0))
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
 # Strictly feasible polynomial via global shrinkage; preserves mean.
 rho=max(.0001,4*K*bd)
 assert rho<.05
 lft=lft*(1-rho)+rho*.5*grid
 rt=rt*(1-rho)+rho*.5*grid
 actual=max(0.,-lft.min(),-rt.min(),(lft-lft[:,[-1]]).max(),(rt-rt[:,[-1]]).max(),abs(rt[:,-1]+lft[:,-1]-1).max())
 if mono:actual=max(actual,-np.diff(lft,axis=1).min(),-np.diff(rt,axis=1).min())
 a,b=d.ij.T
 coeff=np.zeros((n,K));np.add.at(coeff,a,lft*probs[:,None]);np.add.at(coeff,b,rt*probs[:,None])
 serr=np.max(abs(coeff-grid[None,:]/n).sum(0))
 uniferr=2*np.max(abs(coeff-grid[None,:]/n),axis=1).sum()+abs(probs.sum()-1)
 assert actual<1.e-9 and uniferr<1.e-7,(actual,uniferr)
 F=np.einsum('nei,ei->ne',Z[:,a,:],lft)+np.einsum('nei,ei->ne',Z[:,b,:],rt)
 return probs,F*2-1,dict(maxbox=actual,maxbias=uniferr,mix=rho,fitms=time0*1.e3,obj=fit.obj_val,gap=abs(fit.obj_val-fit.obj_val_dual),feas=err,bound=bd,status=str(fit.status),degree=sum(probs>1.2*.001/m))

def correction(label,data,K,full=True):
 (x,y,g,_),(X,Y,G,_)=data
 d=Design(x);vals=X[:,d.ij].mean(2);target=X.mean(1)
 rows=[];pres={}
 def record(name,p,f,info,unbiased=True):
  b=f-target[:,None];v=(b*b)@p;bias=b@p
  loss=v.mean();agg=max(0.,loss-np.mean(bias*bias))/len(X)+bias.mean()**2
  top=abs(f).max()
  if unbiased:assert abs(bias).max()<1.e-7
  if name in ['safe','mono','fixed','uniformFit']:assert top<=1.+1.e-8
  cost=(((f-Y[:,None])**2)@p).mean()if Y is not None else -1.
  pres[name]=v
  rows.append(dict(**label,n=len(x),N=len(X),groups=len(set(G)),judges=x.shape[1],K=K,method=name,mse=loss,target=cost,agg=agg,meanbias=bias.mean(),largest=abs(bias).max(),top=top,exceed=(abs(f)>1.+1.e-8).mean(0)@p,**info))
 match=d.assign(d.local.sum((1,2))*.25+(d.m[d.ij].mean(1)-d.m.mean())**2)
 p,F,inf=bounded(d,x,X,K)
 record('safe',p,F,inf);blank={k:-1 for k in inf}
 record('same',p,vals,blank);record('match',match,vals,blank);record('uniform',d.u,vals,blank)
 if full:
  for name,mode,mono in [('mono','joint',True),('fixed','fixed',False),('uniformFit','uniform',False)]:
   q,V,j=bounded(d,x,X,K,mode,mono=mono)
   record(name,q,V,j)
  for name,p,beta,off,inf in d.make():
   if name not in ['match','joint','uniformFit']:continue
   F=np.einsum('nei,ei->ne',X[:,d.ij],beta)+off
   record('aff'+name,p,F,blank);record('clip'+name,p,F.clip(-1,1),blank,False)
   if name=='joint':
    base=x[:,d.ij];mu=base.mean(0);A=base-mu
    D=np.einsum('nei,nej->eij',A,A)+np.eye(2)
    o=x.mean(1);reg=np.linalg.solve(D,np.einsum('nei,n->ei',A,o-o.mean()))
    v=o.mean()+np.einsum('nei,ei->ne',X[:,d.ij]-mu,reg)
    loss=np.mean((o.mean()+np.einsum('nei,ei->ne',A,reg)-o[:,None])**2,axis=0)
    record('teacher',p,v,blank,False);record('bestteacher',np.eye(len(p))[loss.argmin()],v,blank,False)
 keys,idx=np.unique(G,return_inverse=True)
 # Identical question-level draws for blocks on identical evaluation rows.
 rng=np.random.default_rng(7711551);B=len(keys)
 V=np.stack([np.bincount(idx,weights=pres[r['method']])for r in rows],axis=1)
 draws=rng.integers(0,B,(2000,B))
 den=np.bincount(idx)[draws].sum(1)
 losses=np.zeros((2000,len(rows)))
 for k in range(len(rows)):losses[:,k]=V[:,k][draws].sum(1)/den
 for j,r in enumerate(rows):
  l,h=np.quantile(losses[:,j]-losses[:,0],[.025,.975])
  r.update(lo=l,hi=h)
 return rows,losses
