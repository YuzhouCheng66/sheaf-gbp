"""80-digit checks independent of floating point eigensolvers."""
from decimal import Decimal as Q,getcontext
getcontext().prec=80
import random,csv
from pathlib import Path
r=random.Random(9102)
def factor(n):
 lo=Q('.6');hi=Q('.84')
 for _ in range(240):
  a=(lo+hi)/2;s=a.sqrt();v=s*((1+s)/(1-s)).ln()/2
  if v>1:hi=a
  else:lo=a
 return lo
def test(N,idx,alpha):
 B=Q(N)
 a=sorted([Q(10)**(r.randint(-12,10))*(1+Q(r.randint(1,100))/101) for _ in range(N)])
 if idx==0:a=[B.sqrt()]*N
 if idx==1:a=[Q(1)+Q(i)*Q('1e-25') for i in range(N)]
 if idx==2:a=[Q('1e14')]*N
 if idx==3:a=[Q('1e-15')]*N
 S=B;h=[];last=Q(0);base=Q(0);args=[];peaks=[];bound=Q(0);violation=Q(0)
 for i,v in enumerate(a,1):
  U=S-(i-1)*v
  if U<=0:break
  args.append(v/U);peaks.append(((1-alpha)/(i*(i-1))).sqrt() if i>1 else Q('Infinity'))
  S+=v;base+=1/v;value=base-i*i/S
  inc=U*U/(S*(S-v)*v);violation=max(violation,abs((value-last)-inc))
  last=value
  h.append(alpha*v*v*inc/(1-alpha*v*inc))
  bound+=1/v-1/(v+h[-1]);violation=max(violation,alpha*last-bound)
 j=max(i for i,t in enumerate(args)if t<=peaks[i])
 common=max(args[j],peaks[j+1])if j+1<len(args)else args[j]
 def f(i,t):return alpha*t/((1+i*t)*(1+(i+1)*t)-alpha)
 assert all(f(i,t)<=f(i,common)+Q('1e-59')for i,t in enumerate(args))
 assert sum(h)<=B and violation<Q('1e-55'),(N,idx,violation)
 return dict(N=N,shape=idx,active=len(h),spent=sum(h)/B,alpha=alpha,residual=violation)
rows=[test(n,i,factor(n))for n in [2,8,32,64,128,256,512]for i in range(20)]
with Path('results/shift/loom2-decimal.csv').open('x') as out:
 w=csv.DictWriter(out,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
