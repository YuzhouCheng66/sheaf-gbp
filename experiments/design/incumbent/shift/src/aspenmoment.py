from aspenfactor import *
def spec(r):
 # Each selected edge has probability 1/(2r).
 # Given one edge AB, l-1 other AB plus l BC and l AC, uniformly placed on remaining vertices.
 I=np.array([(i,j)for i in range(3*r)for j in range(i+1,3*r)if i//r!=j//r])
 m=len(I);X=np.zeros((m,m));l=r//2
 for a,(i,j) in enumerate(I):
  for b,(k,h)in enumerate(I):
   if a==b:f=1.
   elif k in (i,j) or h in (i,j):f=0.
   elif (i//r,j//r)==(k//r,h//r):f=(l-1)/(r-1)**2
   else:f=l/(r*(r-1))
   X[a,b]=f/(2*r)
 M=m*X/(3*l)**2-1/m
 u,v=2/(3*(r-1)),(2*r-3)/(3*(r-1)**2)
 vals=np.linalg.eigvalsh(M)
 target=np.sort(np.r_[np.zeros(3*r),np.full(3*(r-1),u),np.full(3*(r-1)**2,v)])
 err=np.max(abs(vals-target));assert err<1.e-11
 return dict(r=r,m=m,lo=v,hi=u,err=err,trace=np.trace(M))
def cross(t,X,d,lab,j):
 z=sets(12);I=z[d>0];A=incidence(I)
 mu=((X[:,I[:,0]]-X[:,I[:,1]])**2).mean(0)
 x=mu-A@np.linalg.lstsq(A,mu,rcond=None)[0]
 u=np.zeros_like(x)
 for a,b in [(0,1),(0,2),(1,2)]:
  mask=(I[:,0]//4==a)&(I[:,1]//4==b)
  B=x[mask].reshape(4,4)
  assert abs(B.mean())<1e-10
  u[mask]=(B-B.mean(1)[:,None]-B.mean(0)[None,:]+B.mean()).ravel()
 B=((x-u)**2).mean();U=(u*u).mean();V=(x*x).mean()
 assert abs(B+U-V)<1.e-11
 pred=B*2/9+U*5/27
 g=np.random.default_rng(75000000+j)
 c=np.array([factor(g)[:,d>0]@mu for _ in range(1024)])
 vv=c.var(1)
 # probability a given arm wins the first selection computed by polynomial quadrature
 nodes,weights=np.polynomial.legendre.leggauss(5)
 def first(c):
  total=np.prod(1-c,axis=1)*c.mean(1)
  for a,b in zip((nodes+1)/2,weights/2):
   v=1-c+a*c
   total+=b*np.prod(v,axis=1)*np.sum(c*c/v,axis=1)
  return total-c.mean(1)
 gain=first(c)
 rep=c.copy();rep[:,1:]=rep[:,1:].mean(1)[:,None];h=first(rep)
 assert np.all(gain>=h-1e-10)and np.all(gain>=8/7*vv-1e-10)and np.all(gain<=8*vv+1e-10)
 return dict(group=lab,task=t,N=len(X),V=V,B=B,U=U,pred=pred,sample=vv.mean(),se=vv.std(ddof=1)/32,first=gain.mean()/4,repeat=h.mean()/4,lowest=(gain-h).min(),reps=len(vv))
if __name__=='__main__':
 i,n=map(int,sys.argv[1:])
 if not i:putrows('spectrum0',[spec(k)for k in [2,4,6,8]])
 L=[]
 for j in range(i,48,n):
  rec,x=secondary(j)
  if rec['retained']>=16:
   I=sets(12)//4;d=(I[:,0]!=I[:,1]).astype(float)
   L.append(cross(rec['task'],x,d/d.sum(),'newbin'if rec['binary']else'newsoft',j))
 for g,H in enumerate([range(27)]+setsnew()):
  for j in range(i,len(H),n):
   lab,t,X,d=getpanel(g,j);L.append(cross(t,X,d,lab,(1+g)*1000+j))
 putrows('moment'+str(i),L)
