"""Exact fractions for product envelope and fixed tree examples. Run once."""
from fractions import Fraction as F
import math,time,itertools
import numpy as np
import crownfit as cf
def moments(n,a,b):
 # One spin with (possibly unnormalized) masses a,b at -1,+1
 t=[a*(-1)**k+b for k in range(7)];s=[F(1)]+[F(0)]*6
 for _ in range(n):
  s=[sum(math.comb(k,j)*s[j]*t[k-j]for j in range(k+1)) for k in range(7)]
 return s
def solve(M,x):
 b=[r+[v]for r,v in zip(M,x)]
 for i in range(len(b)):
  d=b[i][i];assert d>0
  b[i]=[v/d for v in b[i]]
  for j in range(len(b)):
   if i!=j:b[j]=[v-b[j][i]*r for v,r in zip(b[j],b[i])]
 return [r[-1] for r in b]
def run(m,e):
 n=m//2;start=time.perf_counter_ns()
 r=[e*F(3,5),e*F(4,5)];I=[(1,0),(0,1),(3,0),(0,3),(1,2),(2,1)]
 def extend(W):
  v=[moments(n,*w) for w in W]
  b=lambda a,c:v[0][a]*v[1][c]
  return b(0,0),[b(*t) for t in I],[[b(t+k,s+l)for t,s in I]for k,l in I]
 dot=lambda x,y:sum(a*b for a,b in zip(x,y))
 _,x,G=extend([((1-v)/2,(1+v)/2)for v in r])
 f=solve(G,x);g=solve([v[:2]for v in G[:2]],x[:2]);S=dot(x,f)-dot(x,g)
 U=0
 for u,v in itertools.product([-1,1],repeat=2):
  a,b,C=extend([((1-u*t)*(1-v*t)/2,(1+u*t)*(1+v*t)/2)for t in r])
  U+=(u*v*a-(u+v)*dot(b,f)+dot(f,[dot(y,f)for y in C]))/4
 ell=(1-e**2)**n;U/=ell
 upper=U/(S+U)
 mid=time.perf_counter_ns()
 tail=0;scale=10**40
 for i,j in itertools.product(range(n+1),repeat=2):
  v=[math.comb(n,i)*math.comb(n,j)*math.prod(((1+h*t)/2)**k*((1-h*t)/2)**(n-k) for k,t in zip([i,j],r))/2 for h in [-1,1]]
  l=sum(v);p=(v[1]-v[0])/l
  val=dot(f,[(2*i-n)**a*(2*j-n)**b for a,b in I])
  tail+=int(l*(val-p)**2*scale)
 low=F(tail,scale);high=F(tail+(n+1)**2,scale);assert S>0 and high<U
 end=time.perf_counter_ns()
 return dict(m=m,e=float(e),numerator=upper.numerator,denominator=upper.denominator,bound=float(upper),truth=float(low/(S+low)),uncert=float(high/(S+high)-low/(S+low)),margin=float(U-high),ms=(mid-start)/1.e6,checkms=(end-mid)/1.e6)
def sst():
 Z=cf.Z*2-1;V=cf.V*2-1;X=V[:,3:];Y=cf.V[:,:3]
 H=np.array([Z[:,I].prod(1)for k in range(4)for I in itertools.combinations(range(4),k)]).T
 def gen(d):
  a=V[:,0]*0.+.5
  for i,j,k in [(0,1,2),(1,3,4),(2,5,6)]:
   a*=((1-d)*(1+.7*V[:,i]*V[:,j]*V[:,k])+d*(1+.6*V[:,i]*V[:,j])*(1+.6*V[:,i]*V[:,k]))/4
  assert np.isclose(a.sum(),1.)
  return a
 for side in ['pos','neg']:
  T=cf.transform(np.load(cf.P/'sst-train.npy')[:,3:],side)
  Q=np.load(cf.P/'sst-test.npy');B=cf.transform(Q[Q[:,1]==1,3:],side)
  kinds=[('tree',cf.tree(T,False)),('coupled',cf.tree(T,True)),('empirical',(np.bincount(cf.code(T),minlength=128)+2/128)/(len(T)+2))]
  if side=='pos':kinds+= [('xor',gen(0)),('mix',gen(.01))]
  for tag,a in kinds:
   for e in [.1,.25,.50,.75,1.]:
    L=np.prod((1+e*Z[:,None,:]*Z[None,:,:])/2,axis=-1)
    W=a[:,None]*L[cf.code(cf.V[:,3:])]
    p=W.sum(0);f=W.T@Y/p[:,None]
    def pred(H):return H@np.linalg.solve((H.T*p)@H,(H.T*p)@f)
    g=pred(H[:,:5]);r=pred(H)
    sv=lambda M:np.linalg.svd(M,full_matrices=False)
    U,d,_=sv((f-g)*np.sqrt(p[:,None]));k=sum(d>1.e-11)
    l=sum(sv((r-g)*np.sqrt(p[:,None]))[1]>1.e-11)
    basis=np.linalg.qr(H*np.sqrt(p[:,None]),mode='reduced')[0]
    D=U[:,:k];M=basis@(basis.T@D);E=D-M
    err=sv(E)[1][0]**2 if k else 0.
    bound=''
    if e<1 and l==k and k:
     ell=(1-e**2)**2*np.exp(np.arctanh(e)*Z@(a@X))
     R=E@np.linalg.inv(np.linalg.cholesky(M.T@M).T)
     val=sv(R*np.sqrt(16*p/ell)[:,None])[1][0]**2
     bound=val/(1+val)
     assert bound>=err-1.e-8
    def loss(y):return (L[cf.code(B[:,3:])]*np.square(y[None]-B[:,None,:3]).mean(2)).sum(1).mean()
    yield dict(side=side,base=tag,e=e,k=k,l=l,worst=err,bound=bound,root=(p@np.square(f[:,0]-r[:,0]))/max(1.e-27,p@np.square(f[:,0]-g[:,0])),test=loss(r)if tag in ['tree','coupled','empirical']else '',clip=loss(r.clip(0,1))if tag in ['tree','coupled','empirical']else '')
if __name__=='__main__':
 cf.save('rational',[run(m,e)for m in [8,20,40,64]for e in [F(1,20),F(1,10),F(1,4),F(1,2)]])
 cf.save('near',list(sst()))
