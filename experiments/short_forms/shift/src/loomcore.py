"""Uniform covariance, query design and readout. No response data loaded on import."""
from glasscore import *
import glasscore as gc
import portcore as pc
from portmodel import shrink
P=Path('private/loom')
def publish(label,rows):
 with (R/('loom-'+label+'.csv')).open('x')as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 print(label,len(rows),flush=True)
def collect(label,items,run):
 try:
  parts=c.gather([v for j,a in enumerate(items)if j%c.size==c.rank for v in run(a)],root=0)
  if c.rank==0:publish(label,sorted(sum(parts,[]),key=lambda z:z['rep']))
 except BaseException:traceback.print_exc();c.Abort(1)
def splitcorr(Z,g,active,cls,mode):
 X=Z[:,::2];U=Z[:,1::2]
 A,E,s,n=shrink(X,X,cls);D,J,d,v=shrink(U[:,active],U[:,active],np.zeros(active.sum(),int)) if active.any() else (0.,0.,0.,0.)
 _,O,u,l=shrink(X,U)
 S=np.array([s,d,2*u]);noise=np.array([n,v,2*l])
 W=np.clip(1-noise/S.clip(1.e-14),0.,1.)
 if mode=='pool':W[:]=np.clip(1-noise.sum()/max(1.e-14,S.sum()),0.,1.)
 if mode=='nocross':W[2]=0.
 if mode=='norisk':W[:]=1.
 if mode=='tie':W[:]=0.
 F=np.eye(g)+A+W[0]*E;G=np.eye(g)
 if active.any():G[np.ix_(active,active)]+=D+W[1]*J
 O*=W[2]
 T=np.linalg.solve(np.linalg.cholesky(F),O)
 T=np.linalg.solve(np.linalg.cholesky(G),T.T)
 cap=1/max(1.,np.linalg.norm(T,2))
 C=np.eye(2*g);C[::2,::2]=F;C[1::2,1::2]=G;C[::2,1::2]=O*cap;C[1::2,::2]=O.T*cap
 return .98*C+.02*np.eye(2*g),W,cap
def fit(Y,key,g,kind='star',mode='split',cls=None):
 n,p=Y.shape;m=p//g;pc.G=g
 assert key.shape==(p,)and m>=3
 if cls is None:cls=np.zeros(g,int)
 mu,a,d,_=pc.local(Y,key,mode=='equal')
 t=a.reshape(g,m,1);K=t@t.transpose(0,2,1)+np.eye(m)*d.reshape(g,1,m)
 X=(Y-Y.mean(0)).reshape(n,g,m).transpose(1,0,2)
 if mode in ('equal','block','dense','one','corr'):
  if mode=='dense':L=oas(Y)[0]+1.e-7*np.eye(p)
  elif mode=='corr':
   h=a/d;B=pc.block(a[:,None]);Z=(Y-Y.mean(0))@pc.block(h[:,None])
   Z/=Z.std(0).clip(1.e-8);C=oas(Z)[0]+1.e-7*np.eye(g)
   scale=np.sqrt(np.diag(C));L=np.diag(d)+B@(C/scale[:,None]/scale[None,:])@B.T
  elif mode=='one':
   F=Y-Y.mean(0);H=F.T@F/n;V=F*F;I=np.arange(p)//m;J=I[:,None]!=I
   rate=np.clip(1-((V.T@V/n-H*H).clip(0)[J]).sum()/n/max(1.e-14,(H[J]**2).sum()),0.,.99)
   L=(1-rate)*block_diag(*K)+rate*H
  else:L=block_diag(*K)
  return dict(mu=mu,K=K,L=L,w=np.zeros(3),cap=1.)
 if kind in ('plain','blend','half','weak'):
  strength={'plain':32,'blend':128,'half':64,'weak':32}[kind]
  if kind=='plain':K=np.eye(m)*(d+a*a).reshape(g,m,1)
  K=(X.transpose(0,2,1)@X+strength*K)/(n+strength)
 else:assert kind in ('star','learned')
 Q=np.stack((a/d if kind=='learned' else key,np.ones(p)),1).reshape(g,m,2)
 active=abs(key.reshape(g,m).sum(1))<m
 if mode=='first':active[:]=False
 if mode=='random':Q[:,:,1]=np.random.default_rng(13951+p).normal(size=(g,m))
 Q[~active,:,1]=0.
 G=Q.transpose(0,2,1)@K@Q;G[~active,1,1]=1.
 V=norm(G);H=Q@V;B=K@H
 Z=X@H;Z=Z@norm(Z.transpose(0,2,1)@Z/n+1.e-4*np.eye(2))
 if mode=='full':
  A=np.linalg.cholesky(K)
  H=np.linalg.inv(A).transpose(0,2,1)*key.reshape(g,1,m)
  Z=X@H;Z=Z@norm(Z.transpose(0,2,1)@Z/n+1.e-4*np.eye(m));Z=Z.transpose(1,0,2).reshape(n,p)
  avg,E,s,noise,w=pc.estimate(Z,cls,m)
  B=K@H;C=np.eye(p)+.98*(avg+w*E);W=np.full(3,w);cap=1.
 else:
  Z=Z.transpose(1,0,2).reshape(n,2*g)
  if mode=='oas':
   C=oas(Z)[0]+np.eye(2*g)*1.e-7;L=block_diag(*norm(diagblock(C,g,2)))
   C=L.T@C@L;W=np.zeros(3);cap=1.
  else:C,W,cap=splitcorr(Z,g,active,cls,mode)
 I=np.eye(len(C));D=block_diag(*B)
 L=block_diag(*K)+D@(C-I)@D.T
 return dict(mu=mu,L=L,C=C,r=B.shape[2],m=m,B=B,V=V,Q=Q,K=K,H=H,w=W,cap=cap)
def design(M,A,T,k,whole=False):
 if whole:
  assert M['m']==10
  return greedy(M,A,T,k)[0]
 return pc.fullseq(M['L'],A,T,k)[0]
def decode(M,A,T,whole=False):
 if whole:return readout(M,A,T,True)
 return pc.dense(M['L'],M['mu'],A,T)
def panel(tag='build'):
 with np.load(P/(tag+'.npz'))as f:return f['Y'],f['X'],f['mask'],f['key'].astype(float)
def bits(y):return (y>3).astype(float)
def form(M,A,T,whole=False):
 B,h=decode(M,A,T,whole)
 return lambda z:(z[:,ids(A) if whole else A]@B+h).clip(0,1)
def planmap():
 with (R/'loom-plan.csv').open()as f:return {int(r['rep']):np.fromstring(r['queries'],dtype=int,sep=' ') for r in csv.DictReader(f)if r['method']=='split'}
