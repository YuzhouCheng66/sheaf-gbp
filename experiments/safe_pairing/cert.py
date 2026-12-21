"""Exact rational proof checker and feedback policies for the four-model theorem.
Pure Python. No numerical optimization and no model inference.
"""
from pathlib import Path
from itertools import product,combinations_with_replacement
from collections import defaultdict,Counter
from math import prod,factorial
from functools import lru_cache
from fractions import Fraction as F
import csv,json
if not __debug__:raise RuntimeError('Verification requires Python assertions. Run without -O or -OO.')
base=Path(__file__).resolve().parent
if not (base/'results').is_dir():base=base.parent
Z=list(product(range(3),(-1,1),(-1,1)))
H=[list(combinations_with_replacement(range(12),t)) for t in range(4)]
allh=sum(H,[])
offset={h:3*i for i,h in enumerate(allh)}
u=3*len(allh);v=u+1
def load_case(mode,case):
 path=base/'results/shift'/('linden-'+('blind'if mode=='blind'else 'opt')+'1.csv')
 csv.field_size_limit(2000000)
 with path.open()as f:
  s=json.loads(next(r['solution'] for r in csv.DictReader(f) if r['key']==mode+case))
 return {k:[F(t).limit_denominator(10**(6 if k=='x'else 8))for t in z]for k,z in s.items()}
@lru_cache(None)
def poly(h):
 if not h:return {():1}
 i,s,t=Z[h[-1]];d=defaultdict(int)
 for a,b in poly(h[:-1]).items():
  for j,c in enumerate((1,s,t,s*t)):
   mon=tuple(sorted(a+((3*i+j-1,) if j else ())))
   d[mon]+=c*b
 return {m:c for m,c in d.items()if c}
def constraints(mode):
 # Each equation is (rhs, dict of integer coefficients).
 for h in allh:
  d=defaultdict(int)
  for i in range(3):d[offset[h]+i]=1
  for a in sorted(set(h)):
   r=list(h);r.remove(a);d[offset[tuple(r)]+Z[a][0]]-=1
  yield int(not h),d
  if mode=='fixed'and len(h)<3:
   for i in [1,2]:yield 0,{offset[h]+i:1,offset[h]:-1}
 if mode=='blind':
  for h in H[1]+H[2]:
   g=tuple(4*Z[e][0]for e in h)
   if g==h:continue
   m=prod(factorial(t)for t in Counter(g).values())//prod(factorial(t)for t in Counter(h).values())
   for i in range(3):yield 0,{offset[h]+i:1,offset[g]+i:-m}
 for t in ([1,2,3] if mode in ('prefix','blind') else [3]):
  for i in [0,1]:
   L=defaultdict(lambda:defaultdict(int))
   for h in H[t]:
    for a,b in poly(h).items():L[a][offset[h]+i]=729*b
   if t==3:
    C=lambda i,j:3*(i==j)-1
    for j,k,l in product(range(3),repeat=3):
     scale=2*64*C(i,j)*C(k,l)
     for a in (0,1):
      positive=tuple(sorted([3*j+a,3*k+1-a,3*l+1-a]))
      negative=tuple(sorted([3*j+1-a,3*k+a,3*l+1-a]))
      L[positive][u+a]-=scale;L[negative][u+a]+=scale
   for mon,row in L.items():yield (0 if mon else 243*4**t),row
 # Two further first-round constraints, independent of the numerical search.
 if mode in ('prefix','blind'):
  for i in (0,1):yield 1,{i:3}
def verify(mode,coefficient):
 x=load_case(mode,'equal')['x'];y=load_case(mode,'sum')['y']
 assert len(x)==v+1 and min(x)>=0 and x[u]==x[v]==coefficient
 if mode in ('prefix','blind'):y.extend([F(0),F(0)])
 if mode!='end' and x[:3]!=[F(1,3)]*3:raise ValueError('The first pull must be uniform')
 eq=list(constraints(mode))
 assert len(eq)==len(y)
 lhs=[F(0)]*len(x);obj=F(0)
 for (b,d),z in zip(eq,y):
  assert sum(x[j]*a for j,a in d.items())==b
  obj+=b*z
  for j,a in d.items():lhs[j]+=a*z
 assert max(lhs[:u])<=0 and lhs[u]<=-1 and lhs[v]<=-1 and obj==-2*coefficient
 print(mode,'exact feasible common coefficient',coefficient,'exact upper bound on sum',-obj,'rows',len(eq))
 return x
def policy(x,h):
 # h contains at most three codes, each the index in Z of a matching
 # and two signs obtained by independent Bernoulli rounding of the two rewards.
 h=tuple(sorted(h));i=offset[h];q=x[i:i+3];s=sum(q)
 return [r/s for r in q] if s else [F(1,3)]*3
def main():
 for mode,c in [('fixed',F(27,16)),('blind',F(243,128)),('prefix',F(81,32)),('end',F(81,32))]:
  x=verify(mode,c)
  for h in allh:assert sum(policy(x,h))==1
  if mode!='end':
   if policy(x,())!=[F(1,3)]*3:raise ValueError('Uniform first action not recovered')
   print('Verified first distribution: 1/3,1/3,1/3')
  if mode=='prefix':
   assert policy(x,(0,4))==[F(1,3),F(2,3),0]
   assert policy(x,(0,6))==[0,F(1,3),F(2,3)]
if __name__=='__main__':main()
