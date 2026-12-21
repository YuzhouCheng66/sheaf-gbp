from kelpreward import *
from kelpnew import newdata
import time
from kelpruns import Design,prism
def bp(H,w):
 # Dense index set for audit. Update only nonzero interactions.
 i,j=np.where(np.triu(H,1)!=0);r=len(i)
 i,j=np.r_[i,j],np.r_[j,i]
 rev=np.r_[np.arange(r,2*r),np.arange(r)]
 x=H[i,j];a=np.diag(H);sz=len(w)
 W=np.abs(H-np.diag(a))/np.sqrt(a[:,None]*a[None,:])
 rho=np.linalg.eigvalsh(W)[-1];assert rho<1
 m=np.zeros(len(i));t=m.copy()
 for step in range(1,30001):
  den=(a+np.bincount(j,weights=m,minlength=sz))[i]-m[rev]
  v=(w+np.bincount(j,weights=t,minlength=sz))[i]-t[rev]
  assert den.min()>0
  m=-x*x/den;t=-x*v/den
  sol=(w+np.bincount(j,weights=t,minlength=sz))/(a+np.bincount(j,weights=m,minlength=sz))
  if step==1:
   delta=w-H@sol
   eps0=max(abs(delta))
   early=sol.copy()
  res=np.linalg.norm((w-H@sol)/np.sqrt(a))/(1-rho)
  if res<1.e-12:break
 assert res<1.e-10
 return sol,step,res,rho,4*step*r,early,eps0
def reduce(d,p,A,s):
 # Solve independent rank-r stalk equations after eliminating each vector into scalar hubs.
 active=p>0;I=d.ij[active];P=p[active]
 R=A[I]/np.sqrt(s[I])[:,:,None]
 delta=A[I].mean(1)-A.mean(0)
 U=R@np.transpose(R,(0,2,1))
 J=np.linalg.inv(np.eye(2)+U)
 Y=np.einsum('eir,er->ei',R,delta)
 G=d.B[active]
 hub=np.einsum('e,eai,eab,ebj->ij',P,G,J,G,optimize=True)
 rhs=np.einsum('e,eai,eab,eb->i',P,G,J,Y,optimize=True)
 h=np.linalg.solve(hub,rhs)
 v=np.einsum('eij,ej->ei',J,Y-h[I])
 z=delta-np.einsum('eir,ei->er',R,v)
 u=-v/np.sqrt(s[I]);fix=G.transpose(0,2,1)@u[:,:,None]
 assert abs((P@fix[:,:,0])).max()<1e-8
 assert abs(np.einsum('eir,er->ei',R,z)-h[I]-v).max()<1e-8
 floor=(len(s)-2)/(2*len(s)**2)*s.sum()
 energy=floor+P@np.einsum('er,er->e',delta,z)
 return .5+u,energy,floor
def evaluate(a,b,dat,tag):
 (x,y,g,_),(X,Y,G,_)=dat;d=Design(x);n=len(d.m)
 schemas=list(d.make());w=d.w;teacher=X.mean(1)
 def predictions(m):
  name,p,c,o,_=m
  err=(np.einsum('nei,ei->ne',X[:,d.ij],c)+o-teacher[:,None])**2@p
  return err
 F=np.column_stack([predictions(z)for z in schemas])
 k=5;_,p,coeff,off,info=schemas[k];use=p>0
 M=(p@d.M).reshape(n,n)
 direct=[];L=[];prec=[];res=0.
 for _ in range(4):
  start=time.perf_counter();t=np.linalg.solve(M,w);direct.append(time.perf_counter()-start)
  start=time.perf_counter();t0,steps,bound,rho,traffic,early,eps0=bp(M,w);L.append(time.perf_counter()-start)
  res=max(res,abs(d.Bi[use]@t0-coeff[use]).max())
 delta=w-M@early
 raw=d.Bi@early
 cf=raw+n/2*delta[d.ij]
 eps1=max(abs(w-np.einsum('e,eij,ei->j',p,d.B,cf)))
 def norm(t):
  return np.sqrt(np.einsum('e,ei,eij,ej->',p,t,d.local,t))
 diff=norm(cf-coeff);proof=np.sqrt(np.sum(delta**2/np.diag(M))/(1-rho))+norm(cf-raw)
 assert eps1<1.e-9 and diff<=proof+1.e-10
 repaired=predictions(('',p,cf,d.m.mean()-(cf*d.m[d.ij]).sum(1),None)).mean()
 B=np.cov(x.T,bias=True);v,U=np.linalg.eigh(B);Af=U*np.sqrt(np.maximum(v,0))
 start=time.perf_counter();coef,energy,floor=reduce(d,p,Af,np.full(n,.02));tim=time.perf_counter()-start
 target=info['trainobj']-w@d.C@w
 grapherr=abs(coeff[use]-coef).max()
 assert grapherr<1e-8 and res<1e-8 and abs(target-energy)<1e-8
 A=Af[:,[-1]];S=np.maximum(np.diag(d.C-A@A.T),.02)
 r,oneenergy,onefloor=reduce(d,p,A,S)
 Cr=A@A.T+np.diag(S);act=p[use]
 truth=np.einsum('ni,nij,nj,n->',r,(d.B[use]@Cr@d.B[use].transpose(0,2,1)),r,act)-w@Cr@w
 assert abs(oneenergy-truth)<1e-8
 pred1=np.einsum('nei,ei->ne',(X-d.m)[:,d.ij[use]],r)+d.m.mean()
 one=((pred1-teacher[:,None])**2@act).mean()
 ids,idx=np.unique(G,return_inverse=True);Q=len(ids)
 rng=np.random.default_rng(jobid(a,b));cs=np.bincount(idx)
 Z=np.stack([np.bincount(idx,weights=F[:,i]-F[:,k])for i in [0,2,3,4,7]],axis=1)
 z=[]
 for i in range(20):
  sel=rng.integers(0,Q,(100,Q))
  z.extend(Z[sel].sum(1)/cs[sel].sum(1)[:,None])
 CIs={}
 for m,(low,hi)in zip(['unif','uniformfit','match','matchfit','same'],np.quantile(z,[.025,.975],axis=0).T):
  CIs[m+'lo']=low;CIs[m+'hi']=hi
 def objective():
  # Training excess under the test distribution if we use source centering.
  E=X-d.m
  J=E.T@E/len(X);a,V=np.linalg.eigh(d.C)
  P=V/np.sqrt(a);v=np.linalg.eigvalsh(P.T@J@P)
  return v.min(),v.max()
 lo,hi=objective()
 assert lo*target-1.e-8<=F[:,k].mean()<=hi*target+1.e-8
 return dict(src=a,dst=b,config=tag,n=n,N=len(X),fit=len(x),MSE=F[:,k].mean(),K=n/(1+(n-2)*F[:,k].mean()/max(1e-20,2*F[:,0].mean())),rankone=one,pc=v[-1]/max(v.sum(),1e-15),base=target,analytic=energy,before=eps0,after=eps1,diff=diff,proof=proof,repaired=repaired,noise=floor,first=oneenergy,firstfloor=onefloor,grapherr=grapherr,bperr=res,rho=rho,iterations=steps,bound=bound,scalars=traffic,maxcoef=abs(coeff[use]).max(),latent_us=tim*1.e6,direct_us=np.median(direct[1:])*1e6,bp_us=np.median(L[1:])*1e6,lo=lo,hi=hi,**CIs)
def run(i,N):
 verify();tasks=[]
 for j,(a,b)in enumerate(jobs()):
  if j%N==i:tasks.append((a,b,pairdata(a,b),'mean'))
 for j,z in enumerate(csv.DictReader(open(R/'prism-panel.csv'))):
  if j%N==i:tasks.append((z['tag'],z['name'],prism(z),'mean'))
 if i<7:
  data=panels();b=sorted(data)[i]
  tasks.append(('nv',b,bundle(data,b),'mean'))
 if i<4:
  data=reward();b=sorted(set(data[-2]))[i]
  tasks.append(('rb',b,splitrb(data,b),'mean'))
 out=[evaluate(*j)for j in tasks]
 put('actual'+str(i),out)
if __name__=='__main__':run(*map(int,sys.argv[1:3]))
