from crownfit import save
from math import comb,factorial
import numpy as np,time
rng=np.random.default_rng(274112)
clock=time.perf_counter_ns
def poly(x,d):
 x=x/max(1.,np.linalg.norm(x)/2)
 s=x@x
 u=np.clip(s,.25,4.)
 ps=range(1,d+1,2)
 K=np.array([[sum(comb(p,j)*u**(q-j)/factorial(q-j) for j in range(min(p,q)+1)) for q in ps] for p in ps])
 y=np.linalg.solve(K,np.ones(len(ps)))
 if d==1:return lambda A:y[0]*(A@x)
 b=x**3
 if d==3:
  def pred(A):
   a=A@x
   return y[0]*a+y[1]*(a**3-3*a*s+2*(A@b))/6
  return pred
 c=x**5;u4=b@x
 def pred(A):
  a=A@x;t=A@b
  f2=(a*a-s)/2
  f3=(a*f2-s*a+t)/3
  f4=(a*f3-s*f2+t*a-u4)/4
  f5=(a*f4-s*f3+t*f2-u4*a+A@c)/5
  return y[0]*a+y[1]*f3+y[2]*f5
 return pred
def gbp(x):
 x=np.clip(x,-.999,.999);b=x/(1-x*x);w=b/(1+x@b)
 return lambda A:A@w
def bp(x):
 w=np.arctanh(np.clip(x,-.999,.999))
 return lambda A:np.tanh(A@w)
def run():
 rows=[]
 for m in (128,512,2048):
  for ratio in (.125,.5,1,4,8,16,32,64):
   n=int(ratio*m);beta=1/np.sqrt(m)
   for rep in range(64):
    rho=beta*rng.choice([-1,1],m)
    counts=2*rng.binomial(n,(1+rho)/2)-n
    test=(2*(rng.random((2048,m))<(1+rho)/2)-1).astype(float)
    methods=dict(refG=lambda:gbp(rho),refB=lambda:bp(rho),fitG=lambda:gbp(counts/n),fitB=lambda:bp(counts/n),signB=lambda:bp(beta*np.tanh(np.arctanh(beta)*counts)),p1=lambda:poly(counts/n,1),p3=lambda:poly(counts/n,3),p5=lambda:poly(counts/n,5))
    for k in rng.permutation(list(methods)):
     t=clock();f=methods[k]();end=clock();p=f(test);out=clock()
     assert np.isfinite(p).all()
     rows.append(dict(m=m,n=n,ratio=ratio,rep=rep,method=k,loss=np.mean((1-p)**2),setup_us=(end-t)/1e3,ns=(out-end)/len(p)))
   print(m,ratio,flush=True)
 save('learn',rows)
if __name__=='__main__':run()
