"""Analytic exact expected quadratic under independent BSC. Fixed-pilot, iid main experiment."""
import numpy as np,csv,itertools,math,time,traceback
from mpi4py import MPI
from pathlib import Path
from functools import lru_cache
import loomcore as lo
from crownfit import save,tab,transform
comm=MPI.COMM_WORLD
@lru_cache(None)
def panel(s,part):
 if s=='ip':
  h=np.load('private/loom/'+('build'if part=='train'else 'eval')+'.npz')
  X=(h['Y']>3).astype(float);mask=h['mask'][:len(X)];key=h['key'];g=16
 elif s in ['st','en']:
  h=np.load(f'private/pulse/{s}-{part}.npz');X=h['data'].astype(float);mask=h['mask'];key=h['key'];g=len(h['dom'])
 elif s in ['arc','gsm8k']:
  h=np.load(f'private/grain/{s}-{part}.npz');X=h['X'][:24].astype(float);mask=h['mask'][:24];g=32;key=np.tile(np.repeat([1.,-1.],5),32)
 else:
  h=np.load(f'private/crown/sst-{part}.npy')
  u=transform(h[h[:,1]==1,3:],s).astype(float)
  U=np.c_[u[:,3:],u[:,:3]]
  return U,None,None,0
 return X,mask,key.astype(float),g
def block(s,b,part):
 X,mask,key,g=panel(s,part)
 if g==0:
  A=X[np.random.default_rng(723016+b).permutation(len(X))[:64]]if part=='train'else X
  return A[:,:4],A[:,4:],np.array([0,0,1,1]),None
 A=X[b,:64]if part=='train'else X[b];L=mask[b].astype(bool)
 cand=L if s=='ip'else np.repeat(L,len(key)//g)
 group=2*np.repeat(np.arange(g),len(key)//g)+(key>0)
 return A[:,cand],A[:,~cand],group[cand],(A,key,g,cand)
def ids():
 return [(s,b)for s in ['ip','st','en','arc','gsm8k','pos','neg'] for b in range(32 if s in ['pos','neg']else len(panel(s,'train')[0]))]
def centre(A):
 return (A.sum(0)+.5)/(len(A)+1)
def unit(groups):
 U=np.eye(groups.max()+1)[groups];U=U[:,U.sum(0)>0]
 return U/np.linalg.norm(U,axis=0)
def Dmat(X,Y):return X.T@Y/len(X)
def off(M):
 A=M.copy();np.fill_diagonal(A,0);return A
def terms(X,Y,B,e):
 # D_i=x_i y_i^T. Exact second- and third-order U-statistics per target.
 n,q=Y.shape;K=Y@Y.T/q;f=e*e;h=n*(n-1)
 Z=[X@b.T for b in B];H=[off(X@z.T)for z in Z];T=[g@K for g in H]
 A=np.array([(g*K).sum()/h for g in H])
 C=np.zeros((2,2));D=C.copy()
 for j,k in itertools.product(range(2),repeat=2):
  E=(Z[j]@Z[k].T)*K
  diag=np.sum((H[j]*H[k])*np.diag(K))
  D[j,k]=(1-f)*np.trace(E)/n+f*diag/h
  C[j,k]=(1-f)*off(E).sum()/h+f*((T[j]*H[k]).sum()-diag)/(h*(n-2))
 return A,C,D-C
def pred(W,w):return w[0]*W[0]+w[1]*W[1]
grid=np.array(list(itertools.product(np.arange(31)/20.,repeat=2)))
def optimize(a,c,both=True):
 g=grid if both else grid[grid[:,1]==0.]
 return g[(((g@c)*g).sum(1)-2*g@a).argmin()]
def weights(X,Y,B):
 D=Dmat(X,Y);return [b@D for b in B]
def cve(X,Y,B,e):
 n=len(X);a=np.zeros(2);c=np.zeros((2,2));q=Y.shape[1]
 for j in range(4):
  v=np.arange(n)%4==j;W=weights(X[~v],Y[~v],B)
  Q=e*e*Dmat(X[v],X[v])+(1-e*e)*np.eye(X.shape[1]);T=Dmat(X[v],Y[v])
  for k in range(2):
   a[k]+=np.sum(W[k]*T)/(4*q)
   for l in range(2):c[k,l]+=np.sum(W[k]*(Q@W[l]))/(4*q)
 return a,c
def loss(X,Y,x,y,W,e):
 # Conditional on complete validation rows, integrate observation noise without Monte Carlo.
 err=Y-y-e*e*((X-x)@W)
 return np.mean(err**2,1)+(1-e*e)*e*e*np.sum(W*W)/Y.shape[1]
def refit(X,Y,U,e,r):
 x=X.mean(0);y=Y.mean(0);D=(X-x)@U
 Q=e*e*Dmat(D,D)+(1-e*e+r)*np.eye(U.shape[1])
 return x,y,U@np.linalg.solve(Q,Dmat(D,Y-y))
def ridge(X,Y,U,e):
 regs=[.001,.01,.1,1.,10.]
 L=np.zeros(len(regs))
 for j in range(4):
  v=np.arange(len(X))%4==j
  for i,r in enumerate(regs):L[i]+=loss(X[v],Y[v],*refit(X[~v],Y[~v],U,e,r),e).mean()
 return refit(X,Y,U,e,regs[L.argmin()])
def train(s,b):
 X0,Y0,G,H=block(s,b,'train');X0=X0*2-1
 n,d=X0.shape;N=48;assert len(Y0)==64
 U=unit(G);I=np.eye(d);P=U@U.T
 V=np.linalg.qr(U,mode='complete')[0][:,len(U.T):]
 z=np.random.default_rng(845900+b).permutation(64);t=z[16:];p=z[:16]
 x=centre((X0[p]+1)*.5)*2-1;y=centre(Y0[p]);X=X0[t]-x;Y=Y0[t]-y
 S=Dmat(X0[p]-x,X0[p]-x)
 def calc(u):
  F=Dmat(X0[u]-X0[u].mean(0),Y0[u])*(len(u)/(len(u)-1))
  return F-P@F
 J=np.mean((calc(z[:32])*calc(z[32:])).sum(0))
 old=None
 if H is not None:
  A,key,g,mask=H
  fit=lo.fit(A,key,g,'half','split',np.repeat(np.arange(5),3) if s=='st' else np.zeros(g,int))
  L=fit['L'];m=fit['mu']
  old=(2*m[mask]-1,m[~mask],4*L[np.ix_(mask,mask)],2*L[np.ix_(mask,~mask)])
 for e in [.1,.25,.5,.75,1.]:
  M=(1-.5*e*e)*I+.5*e*e*S
  B=[A@np.linalg.solve(A.T@M@A,A.T) for A in (U,V)]
  start=time.perf_counter_ns()
  a,C,V0=terms(X,Y,B,e)
  Q=C+V0/N
  w=optimize(a,Q);wc=optimize(a,Q,False)
  us=(time.perf_counter_ns()-start)/1000
  start=time.perf_counter_ns();ac,Qc=cve(X,Y,B,e);wcv=optimize(ac,Qc)
  cvus=(time.perf_counter_ns()-start)/1000
  W=weights(X,Y,B)
  p0=(2*a[1]-C[1,1]-2*C[0,1]);p1=V0[1,1]+2*V0[0,1]
  pr=(p0-p1/N)*e*e
  v=dict(tag=s,rep=b,e=e,n=N,m=d,r=U.shape[1],J=J,count=w[0],detail=w[1],wc=wc[0],cvc=wcv[0],cvd=wcv[1],pop=p0*e*e,tax=p1*e*e,forecast=pr,us=us,cvus=cvus)
  models={name:(x,y,pred(W,c))for name,c in [('fixedC',[1,0]),('fixedR',[1,1]),('tuned',w),('tunedC',wc),('cv',wcv)]}
  models['ridgeR']=ridge(X0,Y0,I,e);models['ridgeC']=ridge(X0,Y0,U,e)
  models['prior']=(x,Y0.mean(0),np.zeros_like(W[0]))
  if old:
   xi,yi,L0,C0=old;models['old']=(xi,yi,np.linalg.solve(e*e*L0+(1-e*e)*I,C0))
  yield v,models
def run(phase):
 out=[];prev={}
 if phase=='score':prev={(v['tag'],int(v['rep']),float(v['e'])):v for v in tab('pre')}
 for j,(s,b)in enumerate(ids()):
  if j%comm.size!=comm.rank:continue
  packs=list(train(s,b))
  if phase=='pre':
   out.extend(v for v,F in packs);continue
  for v,F in packs:
   for k,t in v.items():
    if k not in ['us','cvus','tag']:assert abs(t-float(prev[s,b,v['e']][k]))<1.e-8
  X,Y,G,_=block(s,b,'test');X=X*2-1;U=unit(G)
  for v,F in packs:
   e=v['e']
   for name,(x,y,W) in F.items():
    L=loss(X,Y,x,y,W,e);gap=abs(W-U@(U.T@W)).max()
    A=y+(X-x)@W if e==1 else None
    nclip=np.mean(((A<0)|(A>1))) if e==1 else ''
    clip=np.square(A.clip(0,1)-Y).mean()if e==1 else ''
    out.append(dict(tag=s,rep=b,e=e,method=name,n=len(X),loss=L.mean(),clip=clip,outside=nclip,countgap=gap,bytes=(W.nbytes+y.nbytes),counts=int(gap<1.e-8)))
 return out
if __name__=='__main__':
 import sys
 try:
  phase=sys.argv[1];res=comm.gather(run(phase),root=0)
  if comm.rank==0:save(phase,sorted(sum(res,[]),key=lambda v:(v['tag'],v['rep'],v['e'])))
 except BaseException:traceback.print_exc();comm.Abort(1)
