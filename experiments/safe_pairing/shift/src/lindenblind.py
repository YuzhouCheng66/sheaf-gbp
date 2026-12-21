import numpy as np, itertools as it
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from collections import defaultdict
from fractions import Fraction as F
from functools import lru_cache
from pathlib import Path
import csv,json
out=Path('results/shift')
M=list(it.product(range(3),(-1,1),(-1,1)))
B=[list(it.combinations_with_replacement(range(12),t)) for t in range(4)]
hist=sum(B,[])
ix={h:i*3 for i,h in enumerate(hist)}
@lru_cache(None)
def obs(h):
 if not h:return {():1}
 q=defaultdict(int);i,y,z=M[h[-1]]
 for p,c in obs(h[:-1]).items():
  for j,a in enumerate([1,y,z,y*z]):
   q[tuple(sorted(p+((3*i+j-1,)if j else ())))]+=c*a
 return {p:c for p,c in q.items()if c}
def system(mode):
 n=3*len(hist)+2
 u=n-2;v=n-1
 rows=[];rhs=[];labels=[]
 def row(k,b):
  labels.append(k);rhs.append(b);rows.append(defaultdict(int));return rows[-1]
 for h in hist:
  r=row(('flow',h),int(not h))
  for i in range(3):r[ix[h]+i]+=1
  for e in sorted(set(h)):
   g=list(h);g.remove(e);r[ix[tuple(g)]+M[e][0]]-=1
  if mode=='fixed' and len(h)<3:
   for i in [1,2]:
    r=row(('fix',h,i),0);r[ix[h]+i]=1;r[ix[h]]=-1
 if mode=='blind':
  from math import factorial,prod
  from collections import Counter
  for h in B[1]+B[2]:
   g=tuple(4*M[i][0]for i in h)
   if g==h:continue
   mult=prod(factorial(z)for z in Counter(g).values())//prod(factorial(z)for z in Counter(h).values())
   for i in range(3):
    r=row(('blind',h,i),0);r[ix[h]+i]=1;r[ix[g]+i]=-mult
 for t in [1,2,3]:
  for i in [0,1]:
   terms={}
   for h in B[t]:
    for p,a in obs(h).items():
     if p not in terms:terms[p]=row(('poly',t,i,p),4**t*243 if not p else 0)
     terms[p][ix[h]+i]+=729*a
   if t==3:
    # V columns = C x/9,C y/9, C=3I-11'. pi−uniform=(2/3) V adj(V'V)c.
    # C'C=3C. H numerator without factor 3 is C_ij C_kl. pi multiplier 2/729.
    for j,k,l in it.product(range(3),repeat=3):
     z=2*4**t*(3*(i==j)-1)*(3*(k==l)-1)
     for col,a,b,c,s in [(u,0,1,1,1),(u,1,0,1,-1),(v,1,0,0,1),(v,0,1,0,-1)]:
      p=tuple(sorted((3*j+a,3*k+b,3*l+c)))
      terms[p][col]-=z*s
 mat=[(i,j,a)for i,r in enumerate(rows)for j,a in r.items()if a]
 I,J,A=zip(*mat);T=coo_matrix((A,(I,J)),shape=(len(rows),n)).tocsr()
 return T,np.array(rhs),labels
def rat(x,limit=1000000):return F(float(x)).limit_denominator(limit)
def record(mode,case):
 T,b,l=system(mode)
 c=np.zeros(T.shape[1]);c[-2:]=[-1,0]if case=='A'else [0,-1]if case=='B'else [-1,-1]
 if case=='equal':
  from scipy.sparse import vstack
  d=np.zeros(T.shape[1],dtype=int);d[-2:]=[1,-1];T=vstack([T,d[None,:]],format='csr');b=np.append(b,0)
 sol=linprog(c,A_eq=T,b_eq=b,bounds=(0,None),method='highs',options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
 assert sol.success,sol.message
 x=sol.x;y=sol.eqlin.marginals
 xx=[rat(i)for i in x];yy=[rat(i,100000000)for i in y]
 def dot(A,z):
  return [sum(int(w)*z[i]for i,w in zip(A.indices[a:b],A.data[a:b])) for a,b in zip(A.indptr,A.indptr[1:])]
 errs=[w-int(k)for w,k in zip(dot(T,xx),b)]
 viol=[w-int(k)for w,k in zip(dot(T.T.tocsr(),yy),c)]
 dup=sum(int(w)*k for w,k in zip(b,yy))
 z=dict(mode=mode,case=case,c1=x[-2],c2=x[-1],r1=str(xx[-2]),r2=str(xx[-1]),pl=float(max(map(abs,errs))),du=float(max(viol)),dual=str(dup),bad=sum(e!=0 for e in errs),den=max(i.denominator for i in xx))
 print(z,flush=True)
 return z,dict(x=x.tolist(),y=y.tolist())
if __name__=='__main__':
 rows=[];store={}
 for m in ['blind']:
  for c in ['equal','A','B','sum']:
   r,s=record(m,c);rows.append(r);store[m+c]=s
 with (out/'linden-blind0.csv').open('x')as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 with (out/'linden-blind1.csv').open('x')as f:
  w=csv.writer(f);w.writerow(['key','solution'])
  for k,v in store.items():w.writerow([k,json.dumps(v)])
