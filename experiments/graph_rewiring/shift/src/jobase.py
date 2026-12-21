import numpy as np
import csv,hashlib
from pathlib import Path
root=Path('private/jo');out=Path('results/shift')
def save(k,rows):
 with (out/f'jo-{k}.csv').open('x',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
  w.writeheader();w.writerows(rows)
def load(key):
 p=f'PEMS{key}'
 a=np.load(root/f'{p}.npz',allow_pickle=False)['data']
 n=a.shape[1]
 assert np.isfinite(a).all() and n in (170,307) and a.shape[0]%288==0
 with (root/f'{p}.csv').open() as f:
  edges=sorted(set(tuple(sorted((int(i),int(j)))) for i,j,c in list(csv.reader(f))[1:] if int(i)!=int(j)))
 e=np.array(edges);assert e.min()>=0 and e.max()<n
 raw=np.stack((a[...,0]/1000,a[...,1].clip(0,1),(a[...,2]/100).clip(0,1)),axis=-1)
 return raw,e
def transform(a):
 return np.stack([a[...,1]*a[...,2],a[...,1]],axis=-1)
def forest(n,e,cost=None):
 p=np.arange(n);mask=np.zeros(len(e),bool)
 for k in (range(len(e)) if cost is None else np.argsort(-cost,kind='stable')):
  a,b=p[e[k]]
  if a!=b:
   p[p==b]=a;mask[k]=True
 return e[mask],p
def calc(a):
 x=a[:,:,0];o=transform(a);m=x.mean(0);v=o.mean(0)
 dx=x-m;z=o-v
 V=np.einsum('tij,tik->ijk',z,z)/len(a)+np.eye(2)*1.e-6
 c=np.einsum('ti,tij->ij',dx,z)/len(a)
 k=np.linalg.solve(V,c[...,None])[:,:,0]
 err=dx-np.einsum('tij,ij->ti',z,k)
 q=(1/(np.mean(err**2,axis=0)+1.e-5)).clip(100,10000)
 return m,v,dx,k,q
def weights(dx,q,e):
 i,j=e.T
 g=np.maximum(1,np.bincount(e.ravel(),minlength=len(q)))
 sd=np.sqrt(np.mean(dx*dx,axis=0))
 rho=np.mean(dx[:,i]*dx[:,j],axis=0)/np.maximum(sd[i]*sd[j],1e-15)
 rho=np.where((sd[i]<1e-10)|(sd[j]<1e-10),0.,rho).clip(-1,1)
 return .25*rho*np.minimum((q/g)[i],(q/g)[j])
def model(par,e,w):
 m,v,dx,k,q=par
 n=len(q);i,j=e.T
 D=q+np.bincount(e.ravel(),weights=np.repeat(abs(w),2),minlength=n)
 J=np.diag(D);J[i,j]=J[j,i]=-w
 U=q[:,None]*k
 # Right hand side prior and local observation offset.
 return J,J@m-(U*v).sum(1),U
def solve(J,B,U,o):
 return np.linalg.solve(J,(B+(o*U).sum(-1)).T).T
def score(y,pred):
 z=(pred-y)*1000
 return dict(n=y.size,sse=np.sum(z*z),sae=np.sum(abs(z)),maxerr=np.max(abs(z)))
def hours(x):
 days=len(x)//288
 for split,start,end in [('val',32,39),('test',days-14,days)]:
  for t in range(288*start,288*end,12):yield split,t

