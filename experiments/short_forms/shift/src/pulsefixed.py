"""Fixed-budget keyed group prediction. No inference at import time."""
from loomcore import *
from functools import lru_cache
P=Path('private/pulse')
def save(table,rows):
 with (R/('pulse-'+table+'.csv')).open('x')as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 print(table,len(rows),flush=True)
@lru_cache(None)
def read(tag,part):
 with np.load(P/f'{tag}-{part}.npz')as f:return f['data'].astype(float),f['mask'],f['key'].astype(float),f['dom']
def tasks(large=False):
 return [(tag,b,n) for tag,n in ([('st',64),('en',64),('en',256)] if large else [('st',64),('en',64)])for b in range(len(read(tag,'train')[0]))]
def launch(label,fn,large=False):
 try:
  L=[u for j,a in enumerate(tasks(large))if j%c.size==c.rank for u in fn(*a)]
  O=c.gather(L,root=0)
  if c.rank==0:save(label,sorted(sum(O,[]),key=lambda a:(a['tag'],a['n'],a['rep'])))
 except BaseException:traceback.print_exc();c.Abort(1)
def query(tag,b,n):
 Y,mask,key,dom=read(tag,'train')
 C,T=np.flatnonzero(mask[b]),np.flatnonzero(~mask[b])
 d=len(key)//len(dom)
 return Y[b,:n],dict(key=key,dom=dom,C=C,T=T,d=d,k=len(C)//2,I=ids(T,d))
def test(tag,b):return read(tag,'test')[0][b]
def direct(mu,L,d):return dict(mu=mu,C=L,L=L,B=None,r=d,m=d)
def model(Y,meta,mode='split'):
 h=meta;d=h['d']
 if mode=='dense':
  return direct(pc.location(Y)[0],oas(Y)[0]+np.eye(Y.shape[1])*1.e-7,d)
 M=fit(Y,h['key'],len(h['dom']),'half',mode,h['dom'])
 if 'B' not in M:return direct(M['mu'],M['L'],d)
 return M
def select(M,h):return gc.greedy(M,h['C'],h['T'],h['k'])[0]
def group(h,A):
 # Raw-coordinate columns for the two signed strata of each observed group.
 d=h['d'];J=ids(A,d)
 U=h['key'][J].reshape(len(A),d)
 Q=block_diag(*np.stack([U>0,U<0],axis=-1)).astype(float)
 assert Q.sum(0).min()>0 and np.all(Q.sum(1)==1)
 size=Q.sum(0)
 bits=int(np.ceil(np.log2(np.prod(size.reshape(-1,2)+1,axis=1))).sum())
 return J,Q,Q/np.sqrt(size),bits
def affine(M,h,A):
 B,t=gc.readout(M,A,h['T'],raw=True)
 return B,t
def loss(Y,Z):return ((Z.clip(0,1)-Y)**2).mean(axis=(-2,-1))
def feed(Y,h,A,M):
 J,Q,U,bits=group(h,A);I=h['I']
 X=Y[:,J];m=M['mu'][J];mu=M['mu'][I]
 B,t=affine(M,h,A);F=X-m
 return dict(J=J,Q=Q,U=U,m=m,mu=mu,F=F,B=B,t=t,I=I,bits=bits,y=Y[:,I])
lams=np.array([10.,1.,.1,.01,.001,.0001])
def path(p,counts=True,zero=False):
 X=p['F'];B=p['B']*(0. if zero else 1.)
 Z=X@p['U'] if counts else X
 R=p['y']-p['mu']-X@B
 g=Z.T@Z
 V=np.linalg.solve(g+len(X)*lams[:,None,None]*np.eye(len(g)),np.broadcast_to(Z.T@R,(len(lams),Z.shape[1],R.shape[1])))
 if counts:V=p['U']@V
 return np.concatenate((B[None],B+V))
def raw(p,W,x):return p['mu']+(x-p['m'])@W
def loo(p,counts):
 X=p['F'];Z=X@p['U'] if counts else X
 B=p['B'];y=p['y'];z=p['mu']+X@B;r=y-z;G=Z.T@Z
 scores=[loss(y,z)]
 for l in lams:
  F=Z@np.linalg.solve(G+(len(X)-1)*l*np.eye(len(G)),Z.T)
  pred=y-(r-F@r)/(1.-np.diag(F)).clip(1.e-9)[:,None]
  scores.append(loss(y,pred))
 return float(min(scores))
def getfit(Y,h):
 M=model(Y,h);A=select(M,h)
 return M,A,feed(Y,h,A,M)
def tune(Y,h,folds,ooo=False):
 # Disjoint equal-size folds in their original order. Each fit reselects.
 scores=[];other=[]
 for v in np.array_split(np.arange(len(Y)),folds):
  X=np.delete(Y,v,axis=0);M,A,p=getfit(X,h)
  V=Y[v];j=p['J'];i=p['I']
  def run(p,zero):
   return np.stack([loss(V[:,i],raw(p,path(p,ct,zero),V[:,j]))for ct in [True,False]])
  scores.append(run(p,False))
  if ooo:other.append(np.vstack([run(p,True),run(feed(X,h,A,model(X,h,'oas')),False)]))
 best=np.mean(scores,0).argmin(1)
 return np.r_[best,np.mean(other,0).argmin(1)] if ooo else best
def projected(p,W):
 U=p['U'];return U@(U.T@W)
def noise(p,W,x):
 Q=p['Q'];d=W-projected(p,W);k=x@Q;m=Q.sum(0)
 return k*(m-k)/np.maximum(1.,m*(m-1))@(Q.T@np.mean(d*d,axis=1))
def decomposition(p,x,y,A,B):
 F=raw(p,A,x);R0=raw(p,B,x);U=projected(p,B)
 proj=raw(p,U,x);u0=proj-p['m']@(B-U);d=R0-u0
 assert abs(d-x@(B-U)).max()<1.e-9
 lin=2*((y-u0)*d).mean();quad=(d*d).mean()
 assert abs(lin-quad-((y-u0)**2-(y-R0)**2).mean())<1.e-9
 s,t,u,w=[float(loss(y,z))for z in [F,R0,proj,u0]]
 return np.array([s-t,u-t,w-t,lin,quad,noise(p,B,x).mean(),w-t-lin+quad])
def train_only(Y,h):
 D=[]
 for v in np.array_split(np.arange(len(Y)),4):
  X=np.delete(Y,v,axis=0)
  _,_,p=getfit(X,h)
  j,k=tune(X,h,3)
  D.append(decomposition(p,Y[v][:,p['J']],Y[v][:,p['I']],path(p,True)[j],path(p,False)[k]))
 return np.mean(D,axis=0)
@lru_cache(None)
def plans():
 with (R/'pulse-frozen.csv').open()as f:return {(z['tag'],int(z['rep']),int(z['n'])):z for z in csv.DictReader(f)}
