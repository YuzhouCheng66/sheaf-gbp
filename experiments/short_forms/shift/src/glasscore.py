"""Block observations and Gaussian reads. No response files accessed on import."""
import numpy as np,csv,traceback,sys,itertools,time
from pathlib import Path
from scipy.linalg import block_diag
from scipy.special import expit
from scipy.optimize import minimize
from sklearn.covariance import oas
from mpi4py import MPI
P=Path('private/glass');R=Path('results/shift')
c=MPI.COMM_WORLD;clock=time.perf_counter
def load(label):
 with np.load(P/f'mg-{label}.npz')as z:return z['Y'].astype(float),z['mask'],z['ms'].astype(float)/1000
def write(file,rows):
 with (R/f'glass-{file}.csv').open('x')as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
 print(file,len(rows),flush=True)
def launch(fn,label,labels=('train','test')):
 try:
  data=[load(t)for t in labels];parts=c.gather([z for b in range(c.rank,len(data[0][0]),c.size) for z in fn(b,*[tuple(y[b]for y in v)for v in data])],root=0)
  if c.rank==0:write(label,sorted(sum(parts,[]),key=lambda r:r['rep']))
 except BaseException:traceback.print_exc();sys.stdout.flush();sys.stderr.flush();c.Abort(1)
def measure(fn,n=1):
 times=[]
 for _ in range(n):
  t=clock();v=fn();times.append(clock()-t)
 return v,float(np.median(times))
def ids(q,d=10):
 return (np.asarray(q)[:,None]*d+np.arange(d)).ravel()
def strq(q):return ' '.join(map(str,q))
def norm(G):return np.linalg.inv(np.linalg.cholesky(G)).transpose(0,2,1)
def diagblock(K,g,r):return K.reshape(g,r,g,r)[np.arange(g),:,np.arange(g),:]
def project(Z,kind):
 n,g,r=Z.shape
 Z=Z.reshape(n,g*r)
 if kind=='coas':
  C=oas(Z)[0]+np.eye(g*r)*1e-7;M=block_diag(*norm(diagblock(C,g,r)))
  return M.T@C@M,np.zeros(3)
 e=np.eye(g*r);v=np.arange(g*r);J=(v[:,None]//r!=v//r)
 C=(Z.T@Z/n)*J
 B=C.reshape(g,r,g,r).sum((0,2))/(g*(g-1))
 avg=np.kron(np.ones((g,g))-np.eye(g),B)
 E=C-avg
 x=Z.reshape(n,g,r);w=x.sum(1)
 U=w[:,:,None]*w[:,None,:]-x.transpose(0,2,1)@x
 ss=((Z**2).T@(Z**2)*J).reshape(g,r,g,r).sum((0,2))-(U**2).sum(0)/(g*(g-1))
 S=(E**2).reshape(g,r,g,r).sum((0,2))
 noise=np.maximum(0.,(ss-n*S)/(n*(n-1)))
 W=np.full((r,r),np.clip(1-noise.sum()/max(1e-14,S.sum()),0,1))
 if kind=='separate':W=np.clip(1-noise/S.clip(1e-14),0,1)
 if kind=='raw':W[:]=1.
 if kind=='shared':W[:]=0.
 H=e+avg+np.tile(W,(g,g))*E
 if kind=='separate':
  A=np.linalg.cholesky(H[::2,::2]);D=np.linalg.cholesky(H[1::2,1::2])
  K=np.linalg.solve(D,np.linalg.solve(A,H[::2,1::2]).T)
  u=max(1.,np.linalg.norm(K,2));H[::2,1::2]/=u;H[1::2,::2]/=u
 return .02*e+.98*H,np.array([W[0,0],W[-1,-1],W[0,-1]])
def model(Y,kind,key=None):
 n,g,m=Y.shape;mu=(Y.sum(0)+1)/(n+2);v=mu*(1-mu)
 if kind=='dense':return direct(mu.ravel(),oas(Y.reshape(n,-1))[0]+np.eye(g*m)*1e-7)
 X=Y-Y.mean(0);U=X.transpose(1,0,2)
 K=(U.transpose(0,2,1)@U+32*np.eye(m)*v[:,:,None])/(n+32)
 if key is None:key=np.tile(np.repeat([1.,-1],m//2),(g,1))
 Q=np.stack((key,np.ones_like(key)),axis=2)
 if kind=='net':Q=Q[:,:,:1]
 if kind=='mass':Q=Q[:,:,1:]
 if kind=='random':Q[:,:,1]=np.random.default_rng(73739).normal(size=(g,m))
 if kind=='weighted':Q[:,:,0]=np.linalg.solve(K,key[:,:,None])[:,:,0]
 V=norm(Q.transpose(0,2,1)@K@Q);H=Q@V;B=K@H
 Z=U@H;Z=Z@norm(Z.transpose(0,2,1)@Z/n+np.eye(H.shape[2])*1e-4)
 C,w=project(Z.transpose(1,0,2),kind)
 return dict(mu=mu.ravel(),C=C,r=Q.shape[2],m=m,B=B,V=V,Q=Q,K=K,H=H,w=w)
def direct(mu,C):return dict(mu=mu,C=C,r=10,m=10,B=None)
def material(M):
 if M['B'] is None:return M['C']
 B=block_diag(*M['B']);C=M['C']
 return block_diag(*M['K'])+B@(C-np.eye(len(C)))@B.T
def ht(M,T):
 r=M['r'];q=ids(T,r)
 if M['B'] is None:return M['C'][:,q]
 return M['C'][:,q]@block_diag(*M['B'][T]).T
def greedy(M,C,T,k=8):
 r=M['r'];H=M['C'][np.ix_(ids(C,r),ids(C,r))].copy()
 F=ht(M,T)[ids(C,r)];avail=list(range(len(C)));seq=[];gains=[]
 for j in range(k):
  I=ids(avail,r).reshape(-1,r)
  A=H[I[:,:,None],I[:,None,:]];B=F[I]
  V=np.linalg.solve(A,B);s=(B*V).sum((1,2));l=int(s.argmax())
  i=I[l];seq.append(C[avail.pop(l)]);gains.append(s[l])
  L=H[:,i];F-=L@V[l];H-=L@np.linalg.solve(A[l],L.T)
 return np.array(seq),np.array(gains)
def readout(M,A,T,raw=False):
 r=M['r'];V=ids(A,r);mu=M['mu'];m=M['m']
 B=np.linalg.solve(M['C'][np.ix_(V,V)],ht(M,T)[V])
 if M['B'] is not None:
  B=block_diag(*M['V'][A])@B
  F=block_diag(*M['Q'][A]);bias=mu[ids(T,m)]-mu[ids(A,m)]@F@B
  return (F@B if raw else B),bias
 return B,mu[ids(T,m)]-mu[ids(A,m)]@B
def counts(Y,A):
 x=Y[:,A];u=x[:,:,:5].sum(2);v=x[:,:,5:].sum(2)
 return np.stack((u-v,u+v),axis=2).reshape(len(x),-1)
def baseline(M,A,T):
 B,h=readout(M,A,T,True);I=ids(A);K=material(M)
 D=np.linalg.solve(K[np.ix_(I,I)],K[np.ix_(I,ids(T))])
 return max(np.abs(B-D).max(),np.abs(h-M['mu'][ids(T)]+M['mu'][I]@D).max())
