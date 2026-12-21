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
 lens=inc.sum(0);low=lens<=1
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
  cross[:,low]=0.
  prob=F@(fac*t)/len(z);root=np.sqrt(prob)[:,None]
  residual=F@cross.T/(len(z)*root)
  U,d,_=np.linalg.svd(residual,full_matrices=False)
  U=U[:,:k];H=root*F
  witness=sv(U.T@H[:,sparse])
  def worst(L):
   basis=np.linalg.qr(H[:,L],mode='reduced')[0]
   return sv(U-basis@(basis.T@U))[0]**2
  yield dict(**item,e=eps,condition=d[k-1]/d[0],null=(d[k]/d[k-1] if len(d)>k else 0.),wmin=witness[-1],pair=worst(lens<=2),cubic=worst(lens<=3),sparse=worst(sparse|low))

from decimal import Decimal as Dec, getcontext
from fractions import Fraction as Rat
import itertools,math,traceback
from mpi4py import MPI
from crownfit import save
comm=MPI.COMM_WORLD
getcontext().prec=108
def conv(z):return Dec(z.numerator)/Dec(z.denominator)
def star(m,asym):
 b=[Rat(2*i+3,2*m+5) for i in range(m)]
 def Q(t):return math.prod(1-t*v*v for v in b)
 def weights(h):
  a=[1/Q(Rat(1))]
  for i,v in enumerate(b):
   t=1/(v*v)
   a.append(t**h/((1-t)*v*math.prod(1-t*w*w for j,w in enumerate(b)if i!=j)))
  for t in [Rat(1,j+1) for j in range(2,m+4)]:
   assert (a[0]+(1-t)*sum(w*v/(1-t*v*v) for w,v in zip(a[1:],b)))*Q(t)==t**h
  return tuple(map(conv,a))
 co=[weights(h) for h in range(m+1)]
 beta=list(map(conv,b));mu=Dec(asym)/3;var=1-mu*mu
 def compute(E,flt=False):
  c=float if flt else Dec;M=c(mu);V=c(var);B=list(map(c,beta));e=c(E);t=e*e
  W=[list(map(c,a)) for a in co]
  d=[1-t*v*v for v in B]
  A=[e*v/r for v,r in zip(B,d)];den=1+V*sum(v*e*s for v,s in zip(B,A))
  risks=[c(0)]*(m+1);base=c(0)
  for Z in itertools.product([-1,1],repeat=m):
   law=[(1+u*M)/2*math.prod((1+e*z*u*v)/2 for z,v in zip(Z,B)) for u in (-1,1)]
   p=sum(law);hub=(law[1]-law[0])/p
   pred=[hub]+[sum(law[j]*(u*v+e*z)/(1+e*z*u*v)for j,u in enumerate([-1,1]))/p for z,v in zip(Z,B)]
   Dz=[z-e*v*M for z,v in zip(Z,B)];r=sum(s*dy for s,dy in zip(A,Dz))/den
   inv=[dy/C-V*s*r for dy,C,s in zip(Dz,d,A)]
   g=[M+V*r]+[v*(M+V*r)+e*(1-v*v)*y for v,y in zip(B,inv)]
   base+=p*(hub-g[0])**2
   for h,a in enumerate(W):
    z=sum(x*y for x,y in zip(a,pred))-sum(x*y for x,y in zip(a,g))
    risks[h]+=p*z*z
  return risks,base
 for e in [Rat(1,10),Rat(1,100),Rat(1,1000)]:
  lo,u=compute(conv(e));hi,v=compute(conv(2*e));ff,_=compute(conv(e),True)
  for h in range(m+1):
   pred=2*h+3-asym;goal=u*conv(e**(2*h)/Q(e*e))**2
   yield dict(m=m,biased=asym,h=h,e=float(e),power=pred,slope=math.log2(float(hi[h]/lo[h]))/2,rel=float(abs(lo[h]/goal-1)),amp=float(lo[h].sqrt()),floatamp=math.sqrt(ff[h]),floatgap=abs(math.sqrt(ff[h])/float(lo[h].sqrt())-1))


def testu():
 from crownbudget import terms
 rng=np.random.default_rng(55211)
 for n in [4,7,12]:
  for m in [3,6,12]:
   for e in [.2,.625,1.]:
    q=4
    X=rng.choice([-1.,1.],(n,m))-rng.uniform(-1,1,m);Y=rng.random((n,q))-rng.random(q)
    U=np.linalg.qr(rng.normal(size=(m,m)))[0]
    B=[(u*rng.uniform(.1,2,u.shape[1]))@u.T for u in (U[:,:2],U[:,2:])]
    Z=X[:,:,None]*Y[:,None,:]
    L=np.stack([np.stack([b@d for b in B]) for d in Z])
    Q=(1-e**2)*np.eye(m)+e**2*X[:,:,None]*X[:,None,:]
    A,C,V=terms(X,Y,B,e);R=np.zeros_like(A);H=np.zeros_like(C);K=H.copy()
    for i,j,k in itertools.permutations(range(n),3):
     R+=(L[i]*Z[j]).sum((1,2))
     W=(Q[k]@L[j]).reshape(2,-1).T
     H+=L[i].reshape(2,-1)@W
     K+=L[j].reshape(2,-1)@W
    z=n*(n-1)*(n-2)*q
    yield dict(n=n,m=m,e=e,a=sup(R/z-A),c=sup(H/z-C),v=sup((K-H)/z-V))
if __name__=='__main__':
 try:
  with OUT.open()as f:jobs=[(z,mode)for z in csv.DictReader(f)if z['mode']=='biased'and int(z['m'])>=3
                      for mode in ['zero','junctions','tips','endpoints','middle','all','cancel']]
  ss=list(itertools.product(range(3,9),range(2)))
  rows=[v for r in jobs[comm.rank::comm.size] for v in trial(*r)]
  parts=[v for r in ss[comm.rank::comm.size] for v in star(*r)]
  allr=comm.gather(rows,root=0);allp=comm.gather(parts,root=0)
  if comm.rank==0:
   save('project',sum(allr,[]));save('sharp',sum(allp,[]));save('ucheck',list(testu()))
 except BaseException:traceback.print_exc();comm.Abort(1)

