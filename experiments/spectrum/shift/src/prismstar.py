"""Ambiguous three-leaf stars. Exact cell probabilities and independent labelled samples.
n observations are sampled as four outcome counts, with the same distribution
as explicitly sampling n independent stars up to symmetry. No per-label loops.
"""
import csv,itertools
from pathlib import Path
import numpy as np
rng=np.random.default_rng(529331)
rows=[]
for den in [3,4,6,8,12,16]:
 r=1./den
 z=np.array(list(itertools.product([-1.,1.],repeat=3)))
 a=np.array([-1.,1.])
 orig=np.prod((1+r*z[:,None,:]*a[None,:,None])/2,axis=2)/2
 p=orig.sum(1)
 q=orig@a/p;g=r*z.sum(1)/(1+2*r*r);f=q-g
 D=4*r**6*(1-r*r)/((1+2*r*r)*(1+3*r*r))
 assert abs((p@(f*f))/D-1)<1.e-9
 assert max(abs(z.T@(p*f)))<1.e-12 and abs(p@f)<1.e-12
 s=np.sign(z.sum(1));cat=(abs(z.sum(1))[:,None]==3)*2+(s[:,None]==a[None,:])
 group=lambda y:np.bincount(cat.ravel(),weights=y.ravel(),minlength=4)
 # Each category has a fixed squared-error contrast per observation.
 val=2*(a[None,:]-g[:,None])*f[:,None]-f[:,None]**2
 score=np.array([val[cat==j][0]for j in range(4)])
 assert abs(score[cat]-val).max()<1.e-12
 def law(t):
  x=p[:,None]*(1+(g+t*f)[:,None]*a[None,:])/2
  assert x.min()>=.045*p.min() and abs(x.sum(1)-p).max()<1.e-14
  assert abs(z.T@(x@a)-r).max()<1.e-13 and abs((x@a).sum())<1.e-13
  return group(x)
 for delta in [.5,.25,.125]:
  low,high=law(.5-delta),law(.5+delta)
  ratio=np.log(high/low)
  for sign,prob in [(-1,low),(1,high)]:
   assert abs(prob@score-sign*2*delta*D)<1.e-12
   for frac in [.0625,.25,1.,4.,16.]:
    n=int(np.ceil(frac/(delta**2*D)));N=40000
    X=rng.multinomial(n,prob,size=N)
    def error(c):
     v=X@c*sign
     return np.mean((v<0)+.5*(v==0))
    rows.append(dict(den=den,delta=delta,sign=sign,factor=frac,D=D,n=n,reps=N,
                     empirical=error(score),optimal=error(ratio),kl=sign*prob@ratio,info=n*D*delta**2))
with Path('results/shift/prism-star.csv').open('x')as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print('stars',len(rows),flush=True)
