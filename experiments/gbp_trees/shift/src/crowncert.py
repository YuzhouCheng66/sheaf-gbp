"""Follow-up. Stable exact Walsh evaluation, matched correction and cancellation stress."""
from prismtree import *
def trial(row,mode):
 m,b,e,tid,rep=[int(row[k])for k in ('m','b','e','topology_id','rep')]
 name,_,edges=list(shapes(m))[tid];assert name==row['topology']
 J,h,mid=[np.fromstring(row[k],sep=' ') for k in ('J','h','mid')]
 J=J.reshape(-1,2);n=m+b;x=spins(n)
 a,c=np.array(edges).T
 if mode not in ('tips','endpoints','all'):h[:m]=0.
 if mode not in ('junctions','endpoints','all'):h[m:]=0.
 if mode not in ('middle','all','cancel'):mid[:]=0.
 if mode=='cancel':
  # Keep a biased internal midpoint, force terminal E[i|+]=-E[i|-].
  for l,(i,j) in enumerate(edges):
   if min(i,j)<m:
    q,r=J[l] if i<j else J[l,::-1]
    h[min(i,j)]=-.25*sum(np.log(np.cosh(mid[l]+r*f+q)/np.cosh(mid[l]+r*f-q)) for f in [-1,1])
 eta=mid+x[:,a]*J[:,0]+x[:,c]*J[:,1]
 logp=x@h+np.logaddexp(eta,-eta).sum(1)
 p=np.exp(logp-logp.max());p/=p.sum()
 table=np.c_[x,np.tanh(eta)]
 u=table-p@table;v=u[:,:m];S=v.T@(p[:,None]*v);V=u.T@(p[:,None]*v)
 z=spins(m);w=p.reshape(len(z),-1).sum(1)
 L=postmean(table,p,m,b)
 k=b;check=b
 for l,(i,j) in enumerate(edges):
  if min(i,j)>=m:
   k+=int(mid[l]!=0)
   t=spins(2);check+=int(abs(np.prod(t,axis=1)@np.tanh(t@J[l]+mid[l]))>1.e-10)
  else:
   leaf=min(i,j);o=max(i,j);k+=int(h[leaf]!=0 or mid[l]!=0)
   cv=[]
   for val in [-1,1]:
    r=p*(x[:,o]==val);r/=r.sum()
    cv.append((r*(x[:,leaf]-r@x[:,leaf]))@table[:,[leaf,n+l]])
   if mode=='cancel':assert abs(cv[0][0]-cv[1][0])<1.e-12 and abs(cv[0][1]-cv[1][1])>1.e-10
   check+=int(sup(cv[0]-cv[1])>1.e-10)
 def cumulant(I):
  out=u.T@(p*v[:,I].prod(1))
  if len(I)==3:
   i,j,l=I;out-=V[:,i]*S[j,l]+V[:,j]*S[i,l]+V[:,l]*S[i,j]
  return out
 def block(terms):
  Y=np.stack([cumulant(t)for t in terms if len(t)==2],1)
  T=np.stack([cumulant(t)for t in terms if len(t)==3],1)
  return nr(sv(Y)),nr(sv(np.c_[Y,T])),sv(np.c_[Y,T])
 P,Q,sp=block(list(combinations(range(m),2))+list(combinations(range(m),3)))
 W,H,sw=block(sparse_terms(m,adjacency(n,edges),0))
 combs=[I for l in range(m+1)for I in combinations(range(m),l)]
 F=np.column_stack([z[:,I].prod(1)for I in combs]);mu=w@z;t=w@F
 C=(L-w@L).T@(w[:,None]*F)
 inc=np.array([[i in I for I in combs]for i in range(m)])
 lens=inc.sum(0);masklow=lens<=1
 D=np.array([[t[combs.index(tuple(j for j in I if j!=i))]for I in combs]for i in range(m)])

 W=[tuple(sorted(x)) for x in sparse_terms(m,adjacency(n,edges),0)]
 sparse=np.array([I in W for I in combs])
 assert sparse.sum()==m-1+2*b
 item=dict(m=m,topology=name,rep=rep,mode=mode,expected=k,predp=P)
 for eps in [.5,.25,.1,.05,.025,.0125]:
  a2=eps**2
  B=V@np.linalg.inv((1-a2)*np.eye(m)+a2*S)
  fac=eps**lens
  cross=(C-B@np.where(inc,D-a2*mu[:,None]*t,a2*C[:m]))*fac
  cross[:,masklow]=0.
  prob=F@(fac*t)/len(z);root=np.sqrt(prob)[:,None]
  residual=F@cross.T/(len(z)*root)
  U,d,_=np.linalg.svd(residual,full_matrices=False)
  U=U[:,:k];H=root*F
  witness=sv(U.T@H[:,sparse])

  # True residual basis U, columns weighted by sqrt(P).
  Q=np.linalg.qr(H[:,lens<=3],mode='reduced')[0]
  proj=Q@(Q.T@U);tail=U-proj
  T=proj.T@proj;J=H[:,sparse]
  basis=np.linalg.qr(proj,mode='reduced')[0]
  decoded=basis@np.linalg.lstsq(J.T@basis,J.T@U,rcond=None)[0]
  density=prob*len(z)
  low=max((1-eps)**m,(1-eps**2)**(m/2)*np.exp(-np.arctanh(eps)*sum(abs(mu))))
  assert density.min()>low-1.e-10
  up=(1+eps)**m
  err=sv(tail)[0]**2
  R=tail@np.linalg.inv(np.linalg.cholesky(T).T)
  def bound(wgt):
   t=sv(R*np.sqrt(wgt[:,None]))[0]**2
   return t/(1+t)
  upper=bound(density/low)
  ref=bound(1+(density-1)**2*(density/low-1))
  lower=bound(density/up)
  ell=(1-eps**2)**(m/2)*np.exp(np.arctanh(eps)*(z@mu))
  prod=bound(density/ell)
  assert min(density-ell)>-1.e-10 and lower-3.e-11<=err<=min(ref,upper,prod)+3.e-11
  yield dict(**item,e=eps,k=k,least=sv(proj)[-1],match=sup(decoded-proj),err=err,lower=lower,coarse=upper,refine=ref,product=prod,actual=density.min(),lb=low,ub=up)

from mpi4py import MPI
from crownfit import save
import math,time,traceback
comm=MPI.COMM_WORLD
def large():
 # Rooted complete binary tree with m leaves at variable depths. Child indices > parent.
 for m in [3,5,7,16,64,256]:
  for asym in range(2):
   rng=np.random.default_rng(m*2130+asym)
   n=2*m-1;par=[(i-1)//2 for i in range(1,n)]
   mu=.27*asym;sign=np.array([-1.,1.])
   beta=rng.uniform(.35,.77,n);alpha=asym*rng.uniform(-.14,.14,n)
   K=np.stack([(1+(alpha[j]+beta[j]*sign[:,None])*sign)/2 for j in range(n)])
   for e in [.1,.5]:
    for h in (2,3,4):
     for moment in [0,1,2]:
      # E_unif D^h times optional posterior means E[root|z], E[leaf|z] and monomial z_1 z_m.
      def evaluate(reps):
       V=spins(reps);d=len(V)
       val=np.ones((n,d))
       if moment>0:val[0]*=V[:,0]
       if moment>1:val[-1]*=V[:,1]
       for j in range(n-1,0,-1):
        if j>=m-1:
         odd=moment==2 and j in [m-1,n-1]
         val[j]*=sum((z if odd else 1)*np.prod(1+e*z*V,1) for z in [-1.,1.])*.5
        tr=np.prod((1+(alpha[j]+beta[j]*V[:,None,:])*V[None,:,:])/2,axis=-1)
        val[par[j-1]]*=tr@val[j]
       return np.prod((1+mu*V)/2,1)@val[0]
      start=time.perf_counter_ns();obs=evaluate(h);tm=(time.perf_counter_ns()-start)/1.e6
      ref=gap=''
      if m<=7:
       v=spins(n);z=spins(m)
       p=(1+mu*v[:,0])/2
       for i,j in enumerate(par,1):p*=(1+(alpha[i]+beta[i]*v[:,j])*v[:,i])/2
       # Aggregate unobserved internal spins at fixed leaf pattern.
       M=(p[:,None]*np.c_[np.ones(len(p)),v[:,0],v[:,-1]]).reshape(-1,len(z),3).sum(0)
       y=np.prod(1+e*z[:,None,:]*z[None,:,:],2)@M
       term=y[:,0]**h
       if moment>0:term*=y[:,1]/y[:,0]
       if moment>1:term*=z[:,0]*z[:,-1]*y[:,2]/y[:,0]
       ref=term.mean();gap=abs(ref-obs)/max(1.,abs(ref));assert gap<1.e-10
      yield dict(m=m,asym=asym,e=e,h=h,moment=moment,obs=obs,ms=tm,ref=ref,gap=gap)

if __name__=='__main__':
 try:
  with OUT.open()as f:jobs=[(z,mode)for z in csv.DictReader(f)if z['mode']=='biased'and int(z['m'])>=3
                      for mode in ['zero','junctions','tips','endpoints','middle','all','cancel']]
  rows=[v for r in jobs[comm.rank::comm.size] for v in trial(*r)]
  allr=comm.gather(rows,root=0)
  if comm.rank==0:
   save('certificate',sum(allr,[]));save('replica',list(large()))
 except BaseException:traceback.print_exc();comm.Abort(1)
