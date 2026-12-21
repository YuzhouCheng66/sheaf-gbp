from fernscore import *
n=12;I=sets(n);B=np.eye(n)[I];w=np.ones(n)/n;pi=2/n;s2=.001
def root(C):
 d,U=np.linalg.eigh(C)
 return (U*np.sqrt(np.maximum(0,d)))@U.T
def msg(M):
 D=np.diag(M);R=M-np.diag(D)
 P=np.zeros_like(M);H=P.copy()
 out=[]
 for i in range(1,501):
  a=D[:,None]+P.sum(0)[:,None]-P.T
  b=w[:,None]+H.sum(0)[:,None]-H.T
  assert a.min()>0
  P=-R**2/a;H=-R*b/a
  u=(w+H.sum(0))/(D+P.sum(0))
  if i in (1,4,16):out.append(u)
  if i>=16 and abs(M@u-w).max()<1e-11:break
 return out+[u],i
def sheaf(A,p):
 # weighted pair coordinates conjugated by sqrt(p), centering at shared teacher
 sel=p>0;P=p[sel];E=I[sel];l=len(E)
 G=np.zeros((2*l,l*n))
 for j,e in enumerate(E):G[j*2:j*2+2,j*n:(j+1)*n]=A[e]/np.sqrt(s2)
 U=np.eye(n)[E.ravel()]*np.sqrt(np.repeat(P,2)/pi)[:,None]
 assert abs(U.T@U-np.eye(n)).max()<1e-10
 V=G-U@(U.T@G)
 rhs=((A[E].mean(1)-A.mean(0))*np.sqrt(P[:,None])).ravel()
 ans=np.linalg.solve(np.eye(n*l)+V.T@V,rhs)
 return (n-2)*s2/(2*n)+rhs@ans
def energy(t,L):
 return (t[None,:]@(L@t)[:,:,None]).ravel()
def run(j):
 _,_,P=fetch(j);X=P[512:-1024];details=identity(j)
 rows=[]
 for T in [128,512]:
  x=X[:T];mu=x.mean(0);z=X[T:]-mu
  S=(x-mu).T@(x-mu)/T;A=root(S);C=S+s2*np.eye(n)
  R=root(C);v=R@w;scale=v@v
  V=np.linalg.inv(B@C@B.transpose(0,2,1))
  L=B.transpose(0,2,1)@V@B
  def mat(p):return (p@L.reshape(len(I),-1)).reshape(n,n)
  def direct(p):return np.linalg.solve(mat(p),w)
  unif=np.ones(len(I))/len(I)
  p=unif.copy()
  t=perf_counter()
  for i in range(128):
   o=direct(p);r=assign(-energy(o,L));gamma=2/(i+3)
   p=(1-gamma)*p+gamma*r
  fwsec=perf_counter()-t
  i1,i2=I.T
  for method,d in [('uniform',unif),('meta',meta(n,2,details['law'])),('match',assign(-((x[:,i1]-x[:,i2])**2).mean(0))),('center',assign(S[i1,i2])),('q',assign(-energy(C@w,L))),('fw',p)]:
   t=perf_counter();M=mat(d);o=np.linalg.solve(M,w);td=perf_counter()-t
   t=perf_counter();sol,steps=msg(M);tg=perf_counter()-t
   base=w@o-scale
   t=perf_counter();alt=sheaf(A,d);ts=perf_counter()-t
   q=(v@R@M@R@v)/scale
   eig,Q=np.linalg.eigh(R@M@R)
   assert eig.min()>0 and eig.max()<1+1e-8
   iso=(1/q-1)*scale
   anis=(((Q.T@v)**2)*((eig-q)**2/eig/q**2)).sum()
   err=max(abs(iso+anis-base),abs(alt-base))
   assert err<1e-8,err
   a=z[:,I].mean(2);m=z.mean(1)
   plainrisk=d@((a-m[:,None])**2).mean(0)
   for key,u in zip(('1','4','16','final','direct'),sol+[o]):
    delta=w-M@u
    beta=(V@(B@u)[:,:,None])[:,:,0]+(B@delta)/pi
    assert abs(d@np.einsum('ei,eij->ej',beta,B)-w).max()<1e-8
    diff=np.einsum('ei,eij->ej',beta,B)-w
    fitted=d@((diff@C)*diff).sum(1)
    y=z@(diff+w).T
    risk=d@((y-m[:,None])**2).mean(0)
    bad=d@((y+mu.mean()<-1.e-9)|(y+mu.mean()>1+1.e-9)).mean(0)
    score=energy(u,L)
    low=2*w@u-assign(-score)@score-scale
    assert min(fitted-base,base-low)>-1e-8
    rows.append(dict(**details,T=T,method=method,steps=key,niter=steps,fitted=fitted,low=low,gap=fitted-low,subopt=fitted-base,risk=risk,bad=bad,raw=plainrisk,iso=iso,anis=anis,q=q,energy=scale,check=err,edges=(d>0).sum(),td=td,tg=tg,ts=ts,fwsec=fwsec,res=abs(delta).max()))
  print(j,T,'ok',flush=True)
 return rows
if __name__=='__main__':
 i,shards=map(int,sys.argv[1:])
 put('frame'+str(i),[r for j in range(i,48,shards)for r in run(j)])
