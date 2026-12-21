from kelpnew import newdata,bundle
from kelpstrict import jobs,pairdata,prism,verify,put,R,cb,sp
from scipy.optimize import linprog
from itertools import combinations
from time import perf_counter
import numpy as np,csv,sys
def experiment(a,b,data,k):
 (x,_,_,_),(X,_,_,_)=data
 x=(x>0).astype(float);X=(X>0).astype(float);n=x.shape[1]
 I=np.array(list(combinations(range(n),k)));m=len(I);q=2**k
 powers=1<<np.arange(k);ix=np.arange(q)
 bits=(ix[:,None]&powers)>0
 mean=bits.mean(1)
 def moments(t):
  z=t[:,I].astype(int)@powers
  r=(z+m*0+np.arange(m)[None,:]*q).ravel()
  y=t.mean(1)
  def bin(w):return np.bincount(r,weights=w,minlength=m*q).reshape(m,q)/len(y)
  return bin(None),bin(np.repeat(y,m)),y@y/len(y)
 train=moments(x);test=moments(X)
 def loss(dat,f):
  u,v,h=dat
  return np.sum(u*f*f-2*v*f,axis=1)+h
 E=np.eye(q);p=E[0];epi=E[-1]
 F=np.vstack([np.zeros(q),E[1:-1],p])
 ctr=F-mean[:,None]*p
 incidence=np.eye(n)[I].sum(1).T
 U=np.ones(m)/m
 t=perf_counter()
 res=linprog(loss(train,mean),A_eq=incidence,b_eq=np.full(n,k/n),bounds=(0,None),method='highs-ds',options={'threads':1})
 assert res.success
 T=(perf_counter()-t)*1000
 def stat(pr,f):
  assert max(abs(incidence@pr-k/n))<1e-7
  return pr@loss(train,f),pr@loss(test,f)
 tu,eu=stat(U,mean);tm,em=stat(res.x,mean)
 basis=[z for i in range(1,k+1)for z in combinations(range(n),i)]
 row={v:i+n for i,v in enumerate(basis)}
 eq=sp.lil_matrix((n+len(basis),m*q));rhs=np.zeros(eq.shape[0]);rhs[:n]=k/n;rhs[n:2*n]=1/n
 blocks=[];cone=[]
 for j,s in enumerate(I):
  loc=slice(j*q,j*q+q)
  for i in s:eq[i,loc]=p
  for r in range(1,q):
   vals=ix[(ix&r)==ix]
   coef=np.array([(-1)**(r.bit_count()-int(v).bit_count())for v in vals])
   eq[row[tuple(s[bits[r]])],loc]=coef@F[vals]
  u,v,h=train
  # minimize second moment, since every feasible table has fixed cross term
  scale=np.sqrt(u[j])[:,None]*F
  root=np.vstack([scale,np.sqrt(.02)*ctr])
  blocks.append(np.vstack([p+epi,p-epi,2*root]))
  cone.append(cb.SecondOrderConeT(2*q+2))
 # Last monomial follows from unanimity and fixed total probability
 eq=eq.tocsc()[:-1];rhs=rhs[:-1]
 H=np.vstack([p,F[1:-1],p-F[1:-1]])
 inp=np.tile(np.r_[.001/m,np.zeros(len(H)-1)],m)
 out=[]
 for mode in ['fixed','joint']:
  t=perf_counter()
  A=eq;d=rhs
  if mode=='fixed':
   A=sp.vstack([sp.kron(sp.eye(m),p),eq[n:]])
   d=np.r_[U,rhs[n:]]
  Z=sp.vstack([A,-sp.kron(sp.eye(m),H),-sp.block_diag(blocks)],format='csc')
  y=np.r_[d,-inp,np.zeros(m*(2*q+2))]
  settings=cb.DefaultSettings();settings.verbose=False;settings.max_iter=220
  settings.tol_gap_abs=settings.tol_feas=settings.tol_gap_rel=1.e-9
  if hasattr(settings,'max_threads'):settings.max_threads=1
  answer=cb.DefaultSolver(sp.csc_matrix((m*q,m*q)),np.tile(epi,m),Z,y,[cb.ZeroConeT(len(d)),cb.NonnegativeConeT(len(inp))]+cone,settings).solve()
  assert str(answer.status)in ('Solved','AlmostSolved'),answer.status
  w=np.array(answer.x).reshape(m,q);pr=w[:,0];assert min(pr)>0
  v=w@F.T/pr[:,None]
  rho=max(.0001,2*k*max(-v.min(),v.max()-1.));assert rho<.05
  f=rho*mean+(1-rho)*v
  z=w.copy();z[:,1:-1]=pr[:,None]*f[:,1:-1]
  err=np.abs(A@z.ravel()-d).sum()
  assert err<1.e-6 and f.min()>=-1.e-10 and f.max()<=1.+1.e-10
  tc,ec=stat(pr,mean);tr,er=stat(pr,f)
  if k==2:assert tr>=tc-1e-7 and er>=ec-1e-7
  out.append(dict(a=a,b=b,k=k,n=n,N=len(X),sets=m,method=mode,train=tr,test=er,tu=tu,eu=eu,tm=tm,em=em,tc=tc,ec=ec,trainlift=tc-tr,lift=ec-er,net=em-er,fitms=(perf_counter()-t)*1000,lpms=T,defect=err,gap=abs(answer.obj_val-answer.obj_val_dual),mix=rho))
  print(a,b,k,mode,tr,er,tc-tr,ec-er,em-er,flush=True)
 return out
if __name__=='__main__':
 i,N=map(int,sys.argv[1:3]);verify();allrows=[];tasks=[]
 if i<4:
  data,_=newdata(i);tasks.append(('nv',str(i),bundle(data,'unused')))
 for j,(a,b)in enumerate(jobs()):
  if (j%6)+4==i:tasks.append((a,b,pairdata(a,b)))
 for j,z in enumerate(z for z in csv.DictReader(open(R/'prism-panel.csv'))if z['tag']=='tau'):
  if j+4==i:tasks.append(('tau',z['name'],prism(z)))
 for task in tasks:
  for k in [2,3]:allrows.extend(experiment(*task,k))
 put('binary'+str(i),allrows)
