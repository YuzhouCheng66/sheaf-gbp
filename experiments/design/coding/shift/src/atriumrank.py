"""Cover [1,infinity). Integer monotone profile transport plus rounded LP weights."""
from fractions import Fraction as F
from pathlib import Path
import csv,sys
from math import prod
Q=10**7
root=Path('results/shift')
def read():
 for p in sorted(root.glob('atrium-cert?.csv')):
  for r in csv.DictReader(p.open()):
   assert __debug__
   yield len(r['groups'].split()),1+8*F(r['t']),tuple(int(r['g'+str(i)])for i in range(1,5))
def transport(vec,source,lower,dim):
 if source<=lower:return vec
 c=source/lower
 out=[]
 for m,r in zip(vec,[3,4,4,4]):
  r=min(r,dim)
  out.append(max(out[-1]if out else 0,int(m/(c-(c-1)*F(m,r*Q)))))
 return tuple(out)
def bounds(v):
 L=[F(162,100),3,F(7,2),F(15,4)]
 if v is None:return tuple(int(z*Q)for z in L)
 def ceil(x):return -((-x.numerator)//x.denominator)
 a=F(162,100)
 return tuple(ceil(min(h,v*a/(1+(v-1)*a/r))*Q)for h,r in zip(L,[3,4,4,4]))
def frontier(a):
 # Keep a subset with no coordinate-dominated duplicate. Omitting a witness only weakens the bound.
 chosen={}
 for j,q in enumerate(a):chosen.setdefault(q,j)
 keep=[]
 for r in sorted(chosen,reverse=True):
  if all(not (v[1]>=r[1] and v[2]>=r[2] and v[3]>=r[3])for v in keep):keep.append(r)
 return keep,[chosen[k]for k in keep]
def compute(first,n,lp=True):
 a=list(read());assert len(a)==705
 assert len(set(s for d,s,q in a))==15
 assert all(sum(s==h for d,s,q in a)==47 for h in set(s for d,s,q in a))
 if lp:
  import numpy as np
  from scipy.optimize import linprog
 result=[]
 for idx in range(first,241,n):
  l=1+F(idx,16);h=l+F(1,16)if idx<240 else None
  u=bounds(h)
  m,ids=frontier([transport(q,s,l,d)for d,s,q in a])
  assert all(all(v[i]<=u[i]for i in range(4))for v in m)
  print(idx,*u,len(m))
  for v in m:print(*v)
  if lp:
   z=np.array(m)/np.array(u)
   q=len(z)
   solve=linprog(np.r_[np.zeros(q),-1.],A_ub=np.c_[-z.T,np.ones(4)],b_ub=np.zeros(4),A_eq=np.r_[np.ones(q),0][None,:],b_eq=[1.],bounds=(0,None),method='highs')
   assert solve.success
   weights=[max(0,round(1000000*w))for w in solve.x[:-1]]
   assert sum(weights)>0
   lower=min(Q*sum(w*v[k]for w,v in zip(weights,m))//(sum(weights)*u[k])for k in range(4))
   best=max(min(Q*v[k]//u[k]for k in range(4))for v in m)
   result.append(dict(idx=idx,l=str(l),h=str(h),count=q,single=best,achieved=lower,mix=' '.join(str(i)+':'+str(w)for i,w in zip(ids,weights)if w)))
 if lp:
  with (root/f'atrium-primal{first}.csv').open('x')as f:
   w=csv.DictWriter(f,fieldnames=list(result[0]));w.writeheader();w.writerows(result)
if __name__=='__main__':compute(int(sys.argv[1]),int(sys.argv[2]),len(sys.argv)==3)
