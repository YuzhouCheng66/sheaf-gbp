"""Best affine-with-recoding search. Import this module before using run."""
import atriumbase as base
from atriumbase import *
raw_metrics=base.metrics
extra=[]
for j in range(3):
 v=parts[j][1]
 for h in range(4):
  u=v.copy()
  if h==1:u[v>1]=5-u[v>1]
  if h==2:u[v<2]=0
  if h==3:u[v>1]=2
  extra.append((None,u))
parts.extend(extra)
def affine_metrics(C):
 a,b,i=raw_metrics(C)
 n=C.sum(2)
 p=n/n.sum(0)
 m=C/np.maximum(1,n[:,:,None])
 norm=lambda v:np.einsum('ij,ij->i',v,v)
 scale=1/np.sum(1/np.maximum(p,1.e-20),axis=0)
 scale[p.min(0)==0]=0
 def merged(x,y):return norm(m[x]-m[y])*p[x]*p[y]/np.maximum(p[x]+p[y],1.e-12)
 first=[];second=[];ids=[]
 for j in range(3):
  A,B,E,F=np.argsort(parts[j][1])
  x=m[A]-m[B];y=m[E]-m[F]
  losses=np.stack([norm(x-y)*scale,norm(x+y)*scale,merged(A,B),merged(E,F)])
  losses=np.maximum(losses,0)
  z=(A,B)
  h=C[A]+C[B];k=C[E]+C[F];f=C.sum(0)
  sq=lambda u:norm(u)/np.maximum(1,u.sum(1))
  first.append((sq(h)+sq(k)-sq(f))/f.sum(1))
  second.append(b[0]-losses.min(0))
  ids.append(15+4*j+losses.argmin(0))
 return tuple(np.concatenate([v[1:],np.stack(w)])for v,w in [(a,first),(b,second),(i,ids)])
def affpredict(Z,chosen,train,y,test,pairs,m,K):
 out=[];prior=np.bincount(y,minlength=K)/len(y);B=book(m).astype(int)
 for r,w in chosen:
  _,_,pid,i,j,h=Z[r];a,b=pairs[int(pid)]
  _,lut=parts[int(h)]
  def code(X):return lut[2*B[int(i),X[:,a]]+B[int(j),X[:,b]]]
  src=code(train);dest=code(test);pred=[]
  for k in [1,0]:
   n=2 if k else 4
   T=np.bincount((src>>k)*K+y,minlength=n*K).reshape(n,K)
   A=np.column_stack([np.ones(n),np.arange(n)%2,np.arange(n)//2])[:,:2 if k else 3]
   cnt=T.sum(1);d=np.sqrt(cnt[:,None])
   mu=T/np.maximum(1,cnt[:,None])
   R=A@np.linalg.lstsq(d*A,d*mu,rcond=None)[0]
   # On unobserved input tuples keep the fitted affine extrapolation for all four legal words.
   tr=1-np.sum(prior**2)-np.mean(np.sum((R[src>>k]-np.eye(K)[y])**2,1))
   assert abs(tr-Z[r,1-k])<1e-8,(tr,Z[r],k)
   pred.append(R[dest>>k])
  out.append((w,np.stack(pred)))
 return out
base.metrics=affine_metrics;base.predict=affpredict
def check():
 rows=[]
 for seed in range(18):
  rng=np.random.default_rng(460+seed);X=rng.integers(3,size=(45,2));Y=rng.integers(3,size=45)
  Z=calc(X,Y,3,3,[(0,1)]);D,W=opts(Z)
  prior=np.bincount(Y,minlength=3)/len(Y);s=np.eye(3)[Y]
  legal=[]
  for f,g in it.product(book(3).astype(int),repeat=2):
   ix=2*f[X[:,0]]+g[X[:,1]]
   for q in it.product(range(4),repeat=4):
    w=np.array(q)[ix];A=np.column_stack([np.ones(len(w)),w//2,w%2])
    u=[]
    for k in [2,3]:
     a=A[:,:k];pred=a@np.linalg.lstsq(a,s-prior,rcond=None)[0]
     u.append(np.sum(pred*pred)/len(s))
    legal.append(u)
  H=np.array(legal)
  er=max(np.max(np.abs(H.max(0)-D)),abs(np.max(np.min(H/D,axis=1))-np.min(Z[W['guard'][0][0],:2]/D)))
  assert er<1.e-11
  rows.append(dict(seed=seed,count=len(H),error=er))
 put('abrute',rows)
