import numpy as np
from pathlib import Path
ROOT=Path('private/ik')
OUT=Path('results/shift')
A=np.array([9*i+j for i in range(5) for j in range(3)])
O=np.array([9*i+j for i in range(5) for j in range(3,9)])
GROUPS=[A]+[np.arange(9*i,9*i+9) for i in range(5)]
def scale(fold):
 with np.load(ROOT/'scale.npz') as a:return a['mean'][fold],a['den'][fold]
def get(fold):
 m,s=scale(fold)
 return np.clip((np.load(ROOT/f's{fold}.npy')-m)/s,-1,1)
def moments(x):
 z=[]
 for g in GROUPS:
  v=x[...,g]
  z.append(v.mean(axis=-2))
  a,b=np.tril_indices(len(g))
  z.append((np.swapaxes(v,-1,-2)@v)[...,a,b]/x.shape[-2])
 return np.concatenate(z,axis=-1)
def parse(f):
 p=0
 for g in GROUPS:
  d=len(g);m=f[...,p:p+d];p+=d
  a,b=np.tril_indices(d);M=np.empty((*m.shape,d))
  M[...,a,b]=M[...,b,a]=f[...,p:p+len(a)];p+=len(a)
  yield m,M-m[...,None,:]*m[...,None]+.08*np.eye(d)
 assert p==405
