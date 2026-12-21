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

 A=np.stack([cumulant(t)for t in combs if len(t)==2],1)
 B=np.stack([cumulant(t)for t in combs if len(t)==3],1)
 Ua,_,Va=np.linalg.svd(A,full_matrices=False)
 Vb=np.linalg.svd(B-Ua[:,:P]@(Ua[:,:P].T@B),full_matrices=False)[2]
 rng=np.random.default_rng(9321+m*1000+tid*20+rep)
 a=F[:,lens==2];g=F[:,lens==3]
 hat=np.c_[a@Va[:P].T,g@Vb[:k-P].T]
 rn=lambda d,s:np.linalg.qr(rng.normal(size=(d,s)),mode='reduced')[0]
 rnd=np.c_[a@rn(a.shape[1],P),g@rn(g.shape[1],k-P)]
 for eps in [.5,.25,.1,.05,.025,.0125]:
  a2=eps**2
  B=V@np.linalg.inv((1-a2)*np.eye(m)+a2*S)
  fac=eps**lens
  cross=(C-B@np.where(inc,D-a2*mu[:,None]*t,a2*C[:m]))*fac
  cross[:,low]=0.
  prob=F@(fac*t)/len(z);root=np.sqrt(prob)[:,None]
  residual=F@cross.T/(len(z)*root)
  U,d,_=np.linalg.svd(residual,full_matrices=False)
  U=U[:,:k];H=root*F;J=H[:,sparse]
  def evaluate(L):
   X=np.linalg.qr(np.c_[H[:,low],root*L],mode='reduced')[0][:,m+1:]
   Z=J.T@X
   D=np.linalg.lstsq(Z,J.T@U,rcond=None)[0]
   return sv(U-X@(X.T@U))[0]**2,sv(U-X@D)[0]**2,sv(Z)[-1]
  oracle,compressed,wm=evaluate(hat)
  yield dict(**item,e=eps,oracle=oracle,compressed=compressed,wmin=wm,random=evaluate(rnd)[0])

from mpi4py import MPI
import crownfit as cf
import traceback
comm=MPI.COMM_WORLD
def sst():
 V=cf.V;X=2*V[:,3:]-1;Y=V[:,:3]
 I,J=np.array(list(combinations(range(4),2))).T
 for side in ['pos','neg']:
  T=cf.transform(np.load(cf.P/'sst-train.npy')[:,3:],side)
  for rep in range(4):
   sel=np.arange(len(T))%4==rep
   a=T[~sel];b=T[sel]
   h=np.bincount(cf.code(b),minlength=128)/len(b)
   for tag,p in [('tree',cf.tree(a,False)),('coupled',cf.tree(a,True)),('empirical',(np.bincount(cf.code(a),minlength=128)+2/128)/(len(a)+2))]:
    x=X-p@X;y=Y-p@Y
    D=(y.T*p)@x
    z=x[:,I]*x[:,J];z-=p@z
    A=(y.T*p)@z
    B=(y.T*h)@z-D[:,I]*(h@x[:,J])-D[:,J]*(h@x[:,I])
    val=lambda Z:Z.sum()/3
    beta=val(A*A);coef=val(A*(2*B-A))
    # Check against the direct expectation at an artificial weak channel in this training fold.
    e=.008;F=2*cf.Z-1
    law=np.prod((1+e*X[:,None,:]*F[None,:,:])/2,axis=2)
    f=(law.T@(p[:,None]*Y))/(p@law)[:,None];g=cf.affine(F,f,F,weights=p@law)
    test=lambda M:np.sum(h[:,None]*law*np.square(Y[:,None,:]-M[None,:,:]).mean(2))
    yield dict(side=side,rep=rep,base=tag,model=beta,gain=coef,check=(test(g)-test(f))/e**4)
if __name__=='__main__':
 try:
  with OUT.open()as f:jobs=[(z,mode)for z in csv.DictReader(f)if z['mode']=='biased'and int(z['m'])>=3
                      for mode in ['zero','junctions','tips','endpoints','middle','all','cancel']]
  rows=[v for r in jobs[comm.rank::comm.size] for v in trial(*r)]
  allr=comm.gather(rows,root=0)
  if comm.rank==0:
   cf.save('frame',sum(allr,[]));cf.save('sign',list(sst()))
 except BaseException:traceback.print_exc();comm.Abort(1)
