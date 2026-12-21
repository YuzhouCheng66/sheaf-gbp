"""Exact empirical two-symbol policy fronts from 2 x 2 x classes contingency tables."""
import numpy as np, time, csv,sys,itertools as it,hashlib
from pathlib import Path
from functools import lru_cache
def put(k,rows):
 with Path('results/shift/atrium-'+k+'.csv').open('x')as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def sha(path):
 with path.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def blocks(x):
 return [(i,j)for i,j in it.combinations(x,2)]
@lru_cache(None)
def book(m):
 return ((np.arange(2**(m-1))[:,None]>>np.arange(m))&1).astype(float)
# First-bit side is one of {0,j} or {j}. The extra bit separates both pairs, or a singleton within the triple.
parts=[]
for j in [1,2,3]:
 p=[0,j]+[a for a in range(4)if a not in [0,j]]
 parts.append((p[:2],np.argsort(p)))
for j in range(4):
 for k in range(4):
  if k!=j:
   h=np.full(4,3);h[j]=0;h[k]=2;parts.append(([j],h))
def metrics(C):
 # C has dimensions four binary input patterns, rows, classes. Counts, not probabilities.
 def e(x):return np.sum(x*x,axis=1)/np.maximum(x.sum(1),1)
 T=C.sum(0);mu=e(T);n=T.sum(1)
 atoms=np.stack([e(x)for x in C])
 pair={(j,k):e(C[j]+C[k]) for j,k in blocks(range(4))}
 full=atoms.sum(0)-mu
 def combine(l):return pair[tuple(sorted(l))]
 U=np.stack([combine([0,j])+combine([i for i in range(1,4)if i!=j])-mu for j in range(1,4)])
 ix=U.argmax(0)
 I=[ix];A=[U.max(0)];B=[full]
 for j in range(4):
  first=atoms[j]+e(T-C[j])-mu
  alt=np.stack([atoms[j]+atoms[k]+combine([i for i in range(4)if i!=j and i!=k])-mu for k in range(4)if k!=j])
  A.append(first);B.append(alt.max(0));I.append(3+3*j+alt.argmax(0))
 return np.stack(A)/n,np.stack(B)/n,np.stack(I)
def pareto(Z):
 # Columns gain1, gain2, pair index, map id1, map id2, collector id.
 a,b=np.round(Z[:,:2].T,13)
 ix=np.lexsort((-b,-a))
 take=np.r_[True,b[ix[1:]]>np.maximum.accumulate(b[ix[:-1]])]
 return Z[ix[take]]
def prune(C,meta):
 a,b,i=metrics(C)
 # Keep only points not dominated by the maximum gain-2 point or maximum gain-1 point
 ia=np.where(a>=a.max()-1e-14,b,-1).max()
 ib=np.where(b>=b.max()-1e-14,a,-1).max()
 r,j=np.where((a>=ib-1e-13)&(b>=ia-1e-13))
 return pareto(np.column_stack([a[r,j],b[r,j],meta[j],i[r,j]]))
def calc(X,Y,m,K,pairs):
 P=book(m);l=len(P)
 def one(inputs):
  # vectorized worker-pair x local categorical maps
  T=np.stack([np.bincount((X[:,u]*m+X[:,v])*K+Y,minlength=m*m*K).reshape(m,m,K)for u,v in inputs])
  out=[]
  for k in range(K):
   a=T[:,:,:,k]
   b=P@a
   w=b@P.T
   left=b.sum(2)[:,:,None]
   right=(a.sum(1)@P.T)[:,None,:]
   out.append([a.sum((1,2))[:,None,None]-left-right+w,right-w,left-w,w])
  return np.stack(out,-1).reshape(4,-1,K)
 res=[];step=max(1,50000//(l*l))
 for j in range(0,len(pairs),step):
  C=one(pairs[j:j+step]);z=np.arange(C.shape[1]);meta=np.column_stack([j+z//(l*l),z//l%l,z%l])
  for u in range(0,len(z),50000):res.append(prune(C[:,u:u+50000],meta[u:u+50000]))
 return pareto(np.concatenate(res))
def opts(Z):
 D=Z[:,:2].max(0);assert min(D)>1.e-12,D
 V=Z[:,:2]/D
 i=np.argmax(V.min(1));delta=V[:,0]-V[:,1]
 ra=V.min(1)[i];best=ra;mix=[(i,1.)]
 anchors=[0]
 for j in range(1,len(Z)):
  while len(anchors)>=2:
   a,b=anchors[-2:]
   if (V[b,0]-V[a,0])*(V[j,1]-V[b,1])-(V[b,1]-V[a,1])*(V[j,0]-V[b,0])>0:break
   anchors.pop()
  anchors.append(j)
 # For decreasing x, increasing y a concave frontier turns counterclockwise.
 for j,l in zip(anchors,anchors[1:]):
  if delta[j]>0 and delta[l]<0:
   p=-delta[l]/(delta[j]-delta[l]);w=p*V[j]+(1-p)*V[l]
   if w.min()>best+1.e-12:best=w.min();mix=[(j,p),(l,1-p)]
 if len(mix)==2:
  j,l=[x[0]for x in mix]
  p=(V[l,1]-V[j,1])/(delta[j]-delta[l])
  assert (V[:,0]*p+V[:,1]*(1-p)).max()<best+1.e-9
 else:
  dx=V[:,0]-V[:,1];m=dx>1.e-12;n=dx< -1.e-12
  assert ((best-V[n,1])/dx[n]).max(initial=0.)<=((best-V[m,1])/dx[m]).min(initial=1.)+1.e-6
 return D,dict(first=[(0,1.)],full=[(len(Z)-1,1.)],guard=[(i,1.)],mixed=mix)
def predict(Z,chosen,train,y,test,pairs,m,K):
 prior=np.bincount(y,minlength=K)/len(y);B=book(m).astype(int);out=[]
 for r,w in chosen:
  _,_,pid,i,j,h=Z[r];a,b=pairs[int(pid)]
  _,lookup=parts[int(h)]
  def route(x):return lookup[2*B[int(i),x[:,a]]+B[int(j),x[:,b]]]
  src=route(train);msg=route(test);pred=[]
  for k in [1,0]:
   z=np.bincount((src>>k)*K+y,minlength=4*K).reshape(4,K);n=z.sum(1)
   T=z/np.maximum(n[:,None],1);T[n==0]=prior
   pred.append(T[msg>>k])
  out.append((w,np.stack(pred)))
 return out
def predict_raw(pairs,pidx,X,y,V,m,K,alpha=0):
 i,j=pairs[pidx];prior=np.bincount(y,minlength=K)/len(y)
 z=np.bincount((X[:,i]*m+X[:,j])*K+y,minlength=m*m*K).reshape(-1,K)
 t=(z+alpha*prior)/np.maximum(z.sum(1,keepdims=True)+alpha,1)
 t[z.sum(1)==0]=prior
 return [(1.,np.stack([t[V[:,i]*m+V[:,j]]]*2))]
def run(desc,X,y,V,m,K,pairs):
 t=time.perf_counter()
 X=np.asarray(X,int);V=np.asarray(V,int);y=np.asarray(y,int)
 assert 0<=X.min()<=X.max()<m and 0<=V.min()<=V.max()<m and y.min()>=0 and y.max()<K
 Z=calc(X,y,m,K,pairs);cost=time.perf_counter()-t
 if min(Z[:,:2].max(0))<1e-12:
  info=dict(**desc,n=len(y),states=len(Z),options=len(pairs)*len(book(m))**2,sec=cost,d1=0,d2=0,first=0,full=0,guard=0,mixed=0,part=-1)
  prior=np.bincount(y,minlength=K)/len(y)
  pr=[(1.,np.tile(prior,(2,len(V),1)))]
  return info,dict.fromkeys(['first','full','guard','mixed','raw','smooth','prior'],pr)
 D,methods=opts(Z)
 p={};r={}
 for tag,ch in methods.items():
  gains=sum(w*Z[i,:2] for i,w in ch);r[tag]=min(gains/D)
  p[tag]=predict(Z,ch,X,y,V,pairs,m,K)
 j=methods['guard'][0][0]
 p['raw']=predict_raw(pairs,int(Z[j,2]),X,y,V,m,K)
 p['smooth']=predict_raw(pairs,int(Z[j,2]),X,y,V,m,K,5)
 p['prior']=[(1.,np.tile(np.bincount(y,minlength=K)/len(y),(2,len(V),1)))]
 info=dict(**desc,n=len(y),states=len(Z),options=len(pairs)*len(book(m))**2,sec=cost,d1=D[0],d2=D[1],**r,part=int(Z[j,-1]))
 return info,p
def evaluate(desc,p,truth,indices=None):
 y=truth if indices is None else truth[indices];targets=np.eye(next(iter(p.values()))[0][1].shape[-1])[y]
 rows=[]
 for method,ps in p.items():
  for k in [0,1]:
   loss=0.;acc=0.
   for w,H in ps:
    Z=H[k]if indices is None else H[k,indices]
    loss+=w*np.mean(np.sum((Z-targets)**2,axis=1));acc+=w*np.mean(Z.argmax(1)==y)
   rows.append(dict(**desc,n=len(y),method=method,k=k+1,brier=loss,accuracy=acc))
 return rows
