from birchfour import af,second,third,four,secondary,save,np
from itertools import combinations,product
from fractions import Fraction as F
from functools import lru_cache
import sys

@lru_cache(None)
def moves(x):
 # x is internal probability of matching A.
 p=x*F(125,128)+F(3,256)
 h=F(3,4)/(1/x**2+1/(1-x)**2)
 return [(float(w),j,r,x+(1-2*j)*h*(r-F(1,3))/w)for j,w in enumerate((p,1-p))for r in (0,1)]
def projection(a,b):
 # Integrate over both choices and all bits. The four-cycle column
 # is parallel to (+,+,-,-); edge identities within a matching cancel.
 t=[(F(1,2),1.)];ret=[];s=0.
 for i in range(4):
  nxt=[];prob=0.
  for x,u in t:
   p=float(x*F(125,128)+F(3,256))
   assert 0<x<1 and 0<p<1
   prob+=u*(p-.5)
   if i<3:
    for w,j,r,y in moves(x):
     c=(a,b)[j]
     nxt.append((y,u*w*(c if r else 1-c)))
  s+=(a-b)*prob/4;ret.append(s);t=nxt
 assert min(ret)>=-1.e-14
 return ret[2:]
def evaluate(n,x,y,u,v):
 # x,y are counts of disagreements on matching A and u,v on B.
 A=x+y;B=u+v;a=A/(2*n);b=B/(2*n);d=a-b
 un=(A-B)*((2*n-B)*(3*n*A-x*x-y*y)-(2*n-A)*(3*n*B-u*u-v*v))
 tn=(A-B)*(4487*2*n*(A-B)+343*(A*A-B*B)-49*((x-y)**2-(u-v)**2))
 U=un/(128*n**4);T=tn/(14400*32*n**3)
 c3,c4=projection(a,b)
 return dict(ucb_num=un,ts_num=tn,ucb4=U,ts3=T,c8_3=c3,c8_4=c4,match3=d*d/8,match4=d*d/4*(1+.5*(1-a)*(1-b)))
if __name__=='__main__':
 k,n=map(int,sys.argv[1:3]);out=[]
 for lab,models in [('test',second),('new',third),('four',four)]:
  af.second=models
  for j in range(k,48,n):
   r,X=secondary(j)
   if r['retained']<16 or not r['binary']:continue
   N=len(X)
   M=np.sum(X[:,:,None]!=X[:,None,:],axis=0).tolist()
   for g,h in combinations(range(3),2):
    for (i,l),(o,z) in product(combinations(range(4*g,4*g+4),2),combinations(range(4*h,4*h+4),2)):
     x,y,u,v=M[i][o],M[l][z],M[i][z],M[l][o]
     out.append(dict(group=lab,task=r['task'],N=N,i=i,l=l,o=o,z=z,x=x,y=y,u=u,v=v,**evaluate(N,x,y,u,v)))
 print(k,len(out),flush=True)
 save('cycle'+str(k),out)
