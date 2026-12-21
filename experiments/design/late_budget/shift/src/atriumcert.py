"""Integer enclosures for Gaussian witnesses. Policy search may use floats.
Certificate verification takes only the discrete symbols, thresholds and integer variance."""
from math import isqrt,prod
from functools import lru_cache
from itertools import product
from fractions import Fraction as F
from pathlib import Path
import csv,sys
D=10**72
R=10**26
Q=10**7
STEP=16
def invtan(q):
 return sum(F((-1)**k,(2*k+1)*q**(2*k+1))for k in range(86))
PI=16*invtan(5)-4*invtan(239)
A=isqrt(int(D*D/(2*PI)))
def expminus(x):
 z=x*x//(2*D)
 s=b=D
 for j in range(1,321):
  b=(b*z)//(D*j);s+=b
  if not b:break
 return D*D//s
@lru_cache(None)
def cdf(x):
 if x<0:return R-cdf(-x)
 if x>12*D:return R
 z=x*x//D;s=b=x
 for j in range(1,321):
  b=b*z//(D*(2*j+1));s+=b
  if not b:break
 return min(R,R//2+(A*expminus(x)*s*R)//(D**3))
GRID=[(k,A*expminus((abs(k)*D)//STEP)*R//(D*D))for k in range(-12*STEP,12*STEP+1)]
def bounds(t):
 # integer upper limits for prefix gains, normalized by the full-data posterior variance per coordinate.
 return [min(162*Q//100 if i==1 else int(4*(1-F(1,2**i))*Q),-(-Q*F(162,100)*(1+8*t)//(1+8*t*F(162,100)/min(4,4**i-1))))for i in range(1,5)]
@lru_cache(None)
def oneaxis(t,h,table,n):
 # h is the fixed observed-space (not standardized) threshold in units 1e-12.
 assert 0<t<=8 and len(table)==16 and set(table)<=set(range(4))
 B=isqrt(int(t*D*D));threshold=h*(D//10**12)
 P=[0]*(4**n);M=P.copy()
 for k,dens in GRID:
  x=(B*k)//STEP
  p=[0,cdf(-threshold-x),cdf(-x),cdf(threshold-x),R]
  l=[b-a for a,b in zip(p,p[1:])]
  assert min(l)>=0
  r=[0]*4
  for a,v in enumerate(l):
   for b,w in enumerate(l):r[table[4*a+b]]+=v*w
  vals=[dens]
  for _ in range(n):vals=[v*u for v in vals for u in r]
  for j,u in enumerate(vals):P[j]+=u;M[j]+=k*u
 den=STEP*R**(2*n+1)
 return [(p*R//den,m*R//(den*STEP))for p,m in zip(P,M)]
def verify(t,groups,h,table,labels):
 assert len(labels)==256 and all(0<=i<256 for i in labels) and sum(groups)==4 and min(groups)>0
 axes=[oneaxis(t,h,table,n)for n in groups];r=len(groups)
 # Conditional mass and first moments of Z indexed by all 256 raw tuples.
 totals=[[0]*(1+r)for _ in range(256)]
 for u,idx in zip(product(*axes),labels):
  p=prod(x[0]for x in u)
  totals[idx][0]+=p
  for j,z in enumerate(u):totals[idx][j+1]+=z[1]*prod(x[0]for b,x in enumerate(u)if b!=j)
 out=[]
 # Every prefix cell in normalized units has <1e-16 absolute moment error.
 unit=R**r;gap=unit//10**16
 for k in range(4):
  n=4**(3-k);lower=0
  for j in range(0,256,n):
   a=[sum(x)for x in zip(*totals[j:j+n])]
   lower+=10**22*sum(max(0,abs(u)-gap)**2 for u in a[1:])//((a[0]+gap)*unit)
  low=int(F(lower,10**22)*(1+8*t)/(8*t)*Q)
  out.append(max(low,out[-1] if out else 0))
 return out
def encode(entry):
 t=F(entry['t']);g=tuple(map(int,entry['groups'].split()));h=int(entry['h'])
 z=tuple(map(int,entry['table']));idx=list(bytes.fromhex(entry['labels']))
 lb=verify(t,g,h,z,idx)
 return lb,bounds(t)
def run(i,n):
 from whisperpop import np,local,design
 from atriumbase import put
 rows=[]
 for j,val in enumerate(['0.0001','0.001','0.005','0.01','0.025','0.05','0.075','0.10','0.125','0.25','0.5','1','2','4','8']):
  if j%n!=i:continue
  t=float(val);u=0
  def new(groups,th,tab,digits,mode):
   nonlocal u
   z=dict(t=val,i=u,mode=mode,groups=' '.join(map(str,groups)),h=round(th*1e12),table=''.join(map(str,tab)),labels=bytes(map(int,digits)).hex())
   low,up=encode(z)
   for b in range(4):
    z['g'+str(b+1)]=low[b];z['u'+str(b+1)]=up[b]
    assert 0<low[b]<=up[b]
   rows.append(z);u+=1
  for g in [[4],[3,1],[2,2],[2,1,1],[1,1,1,1]]:
   for a in [1.,.6,.75,.9,1.1,1.25,1.4,1.55,1.7]:
    th=a*np.sqrt(1+t);tab=local(t,th,121)
    _,dig,pred=design(t,th,121,tab,g)
    new(g,th,tab,dig@np.array([64,16,4,1]),'greedy')
  for tag in ['signpair','fine']:
   tab=[2*(a//2)+(b//2 if tag=='signpair'else int(a in [0,3]))for a in range(4)for b in range(4)]
   dig=[]
   for vals in product(range(4),repeat=4):
    bits=[q//2 for q in vals]+[q%2 for q in vals]
    dig.append(sum(b<<(7-k)for k,b in enumerate(bits)))
   new([1,1,1,1],np.sqrt(1+t),tab,dig,tag)
  print(val,'done',flush=True)
 put('cert'+str(i),rows)
if __name__=='__main__':run(*map(int,sys.argv[1:]))
