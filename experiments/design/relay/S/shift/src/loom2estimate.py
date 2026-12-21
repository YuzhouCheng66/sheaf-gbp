"""Finite calibration for one unknown direction. Measure in units of full target variance."""
from loom2core import *
from scipy.special import ive
def suite():
 rows=[]
 m=65536
 for d in (4,16,64):
  B=d;v=4.;f=lambda x:x/(x+v)
  for n in (1,4,16,64,256,1024):
   rng=np.random.default_rng(38117+10000*d+n)
   t=1.+rng.normal(size=m)/np.sqrt(n)
   a=np.sqrt(t*t+rng.chisquare(d-1,size=m)/n)
   z=t/a;k=n*a
   h=ive(d/2,k)/ive(d/2-1,k)
   minor=h/k;c=1-(d-1)*minor
   assert np.isfinite(h).all()and np.min(c-minor)>-1.e-10
   p=np.sqrt(c);q=np.sqrt(minor)
   lam=(B+d*v)/(p+(d-1)*q)
   x=np.minimum(B,p*lam-v);y=(B-x)/(d-1)
   assert x.min()>=-1.e-8 and y.min()>=-1.e-8
   g=f(x)*z**2+f(y)*(1-z**2);mean=f(x)*c+f(y)*(1-c)
   pre=f(B)*z**2
   nr=(2*h*z-h*h)*f(B);plug=(2*z-1)*f(B)
   assert np.min(mean-np.maximum(f(B/d),f(B)*c))>-1.e-9
   def check(dif):
    se=dif.std(ddof=1)/np.sqrt(m)
    return dif.mean()/max(se,1.e-12)
   row=dict(d=d,n=n,m=m,known=f(B),flat=f(B/d),reveal=g.mean(),post=mean.mean(),focus=pre.mean(),frozen=nr.mean(),frozenpost=f(B)*np.mean(h*h),plugin=plug.mean(),
    zreveal=check(g-mean),zfrozen=check(nr-f(B)*h*h),sat=np.mean(x>=B-1.e-9),pairedse=(g-pre).std(ddof=1)/np.sqrt(m))
   rows.append(row)
 return rows
if __name__=='__main__':save('estimate',suite())
