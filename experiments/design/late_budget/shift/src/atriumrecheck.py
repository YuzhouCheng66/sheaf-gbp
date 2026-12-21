"""Recompute all lower witnesses, independently rebuild interval inputs and check delivered mixtures."""
from atriumcert import encode
import csv,sys
from fractions import Fraction as F
from pathlib import Path
a,n=map(int,sys.argv[1:])
assert __debug__
def records(key):return list(csv.DictReader(Path(f'results/shift/atrium-{key}.csv').open()))
def coords(r,k):return tuple(int(r[k+str(i)])for i in range(1,5))
unit=10**7
book=[]
for i in range(n):
 rows=records('cert'+str(i))
 for r in rows:
  if i==a:
   l,u=encode(r)
   assert tuple(l)==coords(r,'g')and tuple(u)==coords(r,'u')
  book.append((1+8*F(r['t']),len(r['groups'].split()),coords(r,'g')))
assert len(book)==705
times=sorted(set(x[0] for x in book))
assert len(times)==15 and all(sum(r[0]==t for r in book)==47 for t in times)
def pull(entry,l):
 v,d,b=entry
 q=[]
 for i,z in enumerate(b):
  r=min(d,4**(i+1)-1)
  j=min(z,int(unit*l*r*z/(unit*r*v-(v-l)*z)))
  q.append(max([j]+q))
 return q
for m in records('primal'+str(a)):
 j=int(m['idx']);l=1+F(j,16);h=l+F(1,16)if j<240 else None
 assert str(l)==m['l']and str(h)==m['h']
 u=[]
 for r,b in zip([3,4,4,4],[16200000,30000000,35000000,37500000]):
  if h:
   cap=F(162*unit*r)*h/(100*r+(h-1)*162)
   b=min(b,-(-cap.numerator//cap.denominator))
  u.append(b)
 mix={int(t.split(':')[0]):int(t.split(':')[1])for t in m['mix'].split()}
 raw=[pull(z,l)for z in book]
 assert min(mix.values())>0
 x=min(sum(raw[t][k]*w for t,w in mix.items())*unit//(u[k]*sum(mix.values()))for k in range(4))
 assert x==int(m['achieved'])and x>=4198000
 # overlapping input choices may be omitted without invalidating the lower certificate
 keep=[]
 for r in sorted(raw,reverse=True):
  if any(all(a>=b for a,b in zip(p,r))for p in keep):continue
  keep.append(r)
 print(j,*u,len(keep))
 for r in keep:print(*r)
