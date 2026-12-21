"""Finite-device design library. Arrays are device, time, axis within each observation."""
import numpy as np, csv,itertools,sys,time,functools
from pathlib import Path
root=Path("private/field")
res=Path("results/shift")
widths=(1,6)
ridge=.001
def table(name,rows):
 with open(res/('field-'+name+'.csv'),'x',newline='')as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def datasets(i):
 return [('rd',8,9),('hg',9,6),('ds',4,5)][i%3]
def read(src):
 def flatten(v):return v.transpose(0,2,1,3).reshape(len(v),-1)
 for f in sorted(root.glob(src+'??.npy')):
  a=np.load(f)
  yield ((src,int(f.stem[2:])),(flatten(a[:,:20]),flatten(a[:,20:])))
class Panel:
 def __init__(self,i):
  self.src,h,m=datasets(i);self.split=h;self.m=m
  self.cond='odd' if i>=3 else 'all'
  self.J=J=list(range(0,m,2 if i>=3 else 1));self.n=len(J)
  self.L=list(range(1,m,2)) if i>=3 else list(range(m))
  self.S=list(itertools.combinations(self.L,2))
  self.all=2**self.n-1
  self.names=[tuple(J[a]for a in range(self.n) if mask>>a&1)for mask in range(self.all+1)]
  def cols(group,d):return np.array([d*g+r for g in group for r in range(d)],int)
  self.yc=[cols(g,15) for g in self.names]
  self.xc=[cols(g,60) for g in self.S]
  tr=[v for (_,u),v in read(self.src) if u<=h]
  assert len(tr)==h
  self.w=w=np.concatenate([np.full(len(a),1/len(a)/h)for a,b in tr])
  self.X,self.Y=[np.concatenate(v)for v in zip(*tr)]
  self.mx,self.my=[w@x for x in [self.X,self.Y]]
  self.sx,self.sy=[np.sqrt(w@(x-mu)**2) for x,mu in [(self.X,self.mx),(self.Y,self.my)]]
  assert min(self.sx.min(),self.sy.min())>0
  self.X=(self.X-self.mx)/self.sx;self.Y=(self.Y-self.my)/self.sy
  self.R=(self.X.T*w)@self.X
  self.D=(self.X.T*w)@self.Y
  self.H=[];self.T=[]
  for c in self.xc:
   H=np.linalg.inv(np.linalg.cholesky(self.R[np.ix_(c,c)]+ridge*np.eye(len(c))))
   self.H.append(H);self.T.append(H@self.D[c])
  self.unit=15*self.n
 def tests(self):
  for src in (('rd','sf') if self.src=='rd' else (self.src,)):
   for (_,u),(x,y) in read(src):
    if u>self.split:yield src,u,(x-self.mx)/self.sx,(y-self.my)/self.sy
 def metrics(self):
  t=time.perf_counter()
  F=np.zeros((len(self.S),self.all+1,2))
  for a,T in enumerate(self.T):
   for mask,y in enumerate(self.yc[1:],1):
    d=T[:,y]
    ev=np.linalg.eigvalsh(d@d.T if len(y)>len(d) else d.T@d)[-6:]
    F[a,mask]=[ev[-1],ev.sum()]
  self.secs=time.perf_counter()-t
  return F/self.unit
 @functools.lru_cache(None)
 def packet(self,a,mask,typ='reg'):
  T=self.T[a][:,self.yc[mask]]
  H,c=self.H[a],self.xc[a]
  if typ=='pca':
   E=np.linalg.eigh(self.R[np.ix_(c,c)])[1][:,::-1][:,:6]
   # Ridge-whiten in the PCA order with a triangular transform
   U=np.linalg.qr(np.linalg.solve(H.T,E),mode='reduced')[0]
  elif typ=='last':
   sel=np.eye(len(c))[:,[57,58,59,117,118,119]]
   Q=np.linalg.qr(np.linalg.solve(H.T,sel),mode='reduced')[0]
   U=Q@np.linalg.svd(Q.T@T,full_matrices=False)[0][:,:6]
  else:U=np.linalg.svd(T,full_matrices=False)[0][:,:6]
  E=H.T@U;O=U.T@T
  scales=4*np.sqrt(self.w@(self.X[:,c]@E)**2)/127
  assert scales.min()>0
  return E,O,scales
def encode(X,E,d,k):
 z=X@E[:,:k]/d[:k]
 q=np.rint(z).clip(-127,127).astype(np.int8)
 assert q.nbytes==len(X)*k
 return q*d[:k],np.mean(np.abs(z)>127)
