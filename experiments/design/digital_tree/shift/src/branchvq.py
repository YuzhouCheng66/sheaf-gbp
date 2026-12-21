import numpy as np
class VQ:
 def __init__(self,x,target,rng):
  n=len(x);A=x[rng.choice(n,min(n,9000),replace=False)]
  self.c=A[rng.choice(len(A),mc,replace=False)].copy()
  for _ in range(10):
   self.b=(self.c**2).sum(1)
   ix=self.apply(A);cnt=np.bincount(ix,minlength=mc)
   r=cnt>0
   self.c[r]=self.bins(A,ix)[r]/cnt[r,None]
  self.b=(self.c**2).sum(1)
  if target is None:self.out=self.c
  else:
   u=self.apply(x);cnt=np.bincount(u,minlength=mc)
   self.out=(self.bins(target,u)+self.c*2)/(cnt[:,None]+2) if target is x else self.bins(target,u)/(cnt[:,None]+2)
 def bins(self,X,ix):return np.stack([np.bincount(ix,weights=v,minlength=mc)for v in X.T],1)
 def ix(self,x):return np.argmin(self.b-2*x@self.c.T,axis=-1).astype(np.uint8)
 def apply(self,X):return np.concatenate([self.ix(a)for a in np.array_split(X,len(X)//1024+1)])
 def predict(self,u):
  idx=self.apply(u.reshape(-1,d)).reshape(u.shape[:-1])if len(u)>32 else self.ix(u)
  return self.out[idx]
 def size(self):return 8*(self.c.size+self.b.size+(self.out.size if self.out is not self.c else 0))
def fit(a,b):
 return np.linalg.solve(a.T@a+1.e-4*len(a)*np.eye(a.shape[1]),a.T@b)
