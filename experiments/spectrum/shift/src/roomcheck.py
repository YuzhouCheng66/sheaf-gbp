"""Shared paired t-intervals for subject/task-level summaries."""
from kccheck import *
from functools import lru_cache
def integ(x,n):
 y=x if n%2==0 else math.sin(x)
 for j in range(2+n%2,n+1,2):y=(math.sin(x)*math.cos(x)**(j-1)+(j-1)*y)/j
 return y
@lru_cache(None)
def crit(df,m):
 lo,hi=0.,1000.
 for _ in range(70):
  c=(lo+hi)*.5
  if 1-integ(math.atan(c/math.sqrt(df)),df-1)/integ(math.pi/2,df-1)>.05/m:lo=c
  else:hi=c
 return hi
def pair(d,m):
 n=len(d);mu=st.mean(d);rad=st.stdev(d)/math.sqrt(n)*crit(n-1,m)
 loo=[(mu*n-x)/(n-1) for x in d]
 return dict(delta=mu,lo=mu-rad,hi=mu+rad,win=sum(x>0 for x in d),tie=d.count(0),med=st.median(d),loo_min=min(loo),loo_max=max(loo))
