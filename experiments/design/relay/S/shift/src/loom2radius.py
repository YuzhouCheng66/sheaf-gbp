from loom2net import *
from jobase import load
from scipy.linalg import eigvalsh
pairs=np.array(list(itertools.combinations(range(12),6)))
def fit(S,reg):
 K,C=S[:12,:12],S[:12,12:]
 A=K[pairs[:,:,None],pairs[:,None,:]]+np.eye(6)*np.trace(K)*reg/12
 W=np.linalg.solve(A,C[pairs])
 e,V=np.linalg.eigh(C[pairs].transpose(0,2,1)@W)
 return e[:,::-1].clip(min=0).cumsum(1)/6,W,V[:,:,::-1]
def losses(S,fp,ids):
 T,W,V=fp;B=np.zeros((18,18))
 for i,j in enumerate(ids):
  proj=V[j,:,:i+1]
  P=np.zeros((18,6));P[pairs[j]]=W[j]@proj@proj.T;P[12:]=-np.eye(6)
  yield P@P.T/6
def diff(S,D):return np.sum(S*D,axis=(-2,-1))
def analyze(S,Q,p,q,meta):
 T,W,V=f=fit(S,.1)
 a=T.argmax(0);l=np.repeat((T@p).argmax(),6)
 D=np.stack(list(losses(S,f,l)))-np.stack(list(losses(S,f,a)))
 dp=np.einsum('i,ijk->jk',p,D);dq=np.einsum('i,ijk->jk',q,D)
 reg=(T[a,np.arange(6)]-T[l,np.arange(6)])
 train=diff(S,D);test=diff(Q,D)
 A=Q-S
 dx=np.sum(A[:12,:12]*dq[:12,:12]);dc=2*np.sum(A[:12,12:]*dq[:12,12:])
 assert abs(dx+dc-(test-train)@q)<1.e-8 and p@reg>=-1.e-9
 # Refit all readouts on evaluation covariance, for diagnostic use only.
 u,_,_=fit(Q,1.e-9)
 gain=q@(u[a,np.arange(6)]-u[l,np.arange(6)])
 lam,P=np.linalg.eigh(S);valid=lam>1.e-10
 assert lam.min()>-1.e-8
 L=P*np.sqrt(lam.clip(min=0))
 e,G=np.linalg.eigh(L.T@dp@L)
 norm=np.abs(e).sum()
 radius=(p@train)/max(norm,1.e-16)
 J=P[:,valid]/np.sqrt(lam[valid]);outside=np.linalg.norm(Q@P[:,~valid])
 actual=np.inf if outside>1.e-7 else np.max(abs(np.linalg.eigvalsh(J.T@Q@J)-1))
 stress=L@(np.eye(18)-.10*(G*np.sign(e))@G.T)@L.T
 assert abs(diff(stress,dp)-p@train+.10*norm)<1e-9
 # Restrict the certificate to directions on which paired loss differences depend.
 def diagnostic(D):
  g,U=np.linalg.eigh(D);U=U[:,abs(g)>1.e-10]
  if not U.shape[1]:return 0,0.,0.,0.,0.,0.
  C=U.T@S@U;B=U.T@Q@U
  e,V=np.linalg.eigh(C);good=e>1.e-10;P=V[:,good]/np.sqrt(e[good])
  shift=np.inf if np.linalg.norm(B@V[:,~good])>1.e-7 else np.max(abs(np.linalg.eigvalsh(P.T@B@P)-1),initial=0)
  d0=diff(S,D);risk=diff(Q,D)
  n=np.abs(np.linalg.eigvalsh(L.T@D@L)).sum()
  assert risk+2.e-7>=d0-shift*n
  return U.shape[1],shift,d0/n if n>1.e-10 else 0.,d0,risk,n
 res={}
 for label,Z in [('samemarg',dp),('testmarg',dq)]:
  for field,z in zip(['active','emp','threshold','base','final','norm'],diagnostic(Z)):res[label+field]=z
 return dict(**meta,**res,static=diff(Q,np.stack(list(losses(S,f,l))))@q,early=diff(Q,np.stack(list(losses(S,f,a))))@q,
  objective=p@reg,law=(q-p)@reg,penalty=q@(train-reg),rawtrain=q@train,covariance=dx,cross=dc,deployed=q@test,
  testrefit=gain,allrefit=q@u.max(0)-(u@q).max(),
  samefit=p@train,sametest=p@test,radius=radius,norm=norm,stress01=p@train-.01*norm,stress10=p@train-.1*norm,
  effective=int(valid.sum()),outside=outside,actual=actual,no_change=int(np.all(a==l)))
def run(key,ix,size):
 a,e=load(key);raw=a[:,:,0].astype(float).reshape(-1,288,a.shape[1])
 nd=len(raw);days=np.arange(nd)
 adj=[set()for i in range(raw.shape[2])]
 for i,j in e:adj[i].add(j);adj[j].add(i)
 p,q,_=stream(6);p=p.sum(0)/p.sum();q=q.sum(0)/q.sum()
 rows=[]
 for i in range(ix,24,size):
  rng=np.random.default_rng(60802+int(key)*100+i);dest=[];cand=[];seen=set()
  for j in rng.permutation(len(adj)):
   free=sorted(adj[j]-seen)
   if j not in seen and len(free)>=2:
    pair=list(rng.choice(free,2,replace=False))
    seen.update([j]+pair);dest.append(j);cand+=pair
    if len(dest)==6:break
  y=raw[:,:,cand+dest]
  for split,ids in [('chronological',days[:32]),('shuffled',np.random.default_rng(71366).permutation(nd)[:32]),('even',days[::2])]:
   z=y-y[ids].mean(0);z/=np.maximum(1.e-6,z[ids].std(axis=(0,1)))
   M=np.einsum('nli,nlj->nij',z,z,optimize=True)/288
   te=np.setdiff1d(days,ids);S=M[ids].mean(0);Q=M[te].mean(0)
   row=analyze(S,Q,p,q,dict(key=key,unit=i,split=split,train=len(ids),test=len(te)))
   T,W,V=f=fit(S,.1);l=np.repeat((T@p).argmax(),6)
   D=np.stack(list(losses(S,f,l)))-np.stack(list(losses(S,f,T.argmax(0))))
   gap=np.einsum('nij,kij,k->n',M,D,q)
   assert abs(gap[te].mean()-row['deployed'])<1.e-9
   row.update(trainpos=np.mean(gap[ids]>0),testpos=np.mean(gap[te]>0),fronthalf=gap[te[:len(te)//2]].mean(),backhalf=gap[te[len(te)//2:]].mean())
   rows.append(row)
 return rows
if __name__=='__main__':
 ix,size=map(int,sys.argv[1:])
 save('radius'+str(ix),run('04',ix,size)+run('08',ix,size))
