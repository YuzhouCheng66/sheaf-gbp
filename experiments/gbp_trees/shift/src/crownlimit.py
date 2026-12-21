"""Fixed-total-signal comparison using combinatorial moments only."""
from math import sqrt,prod,comb
from itertools import product
import numpy as np
from crownfit import save,tab

def compute(m,u,ratio):
 n=m//2
 t=[sqrt(u/(n*(1+ratio**2)))*x for x in (1,ratio)]
 words=[(1,0),(0,1)]+[(i,3-i) for i in range(4)]
 def cross(a,b,p):
  return sqrt(comb(n,a)/comb(n,b))*sum(comb(a,k)*comb(n-a,b-k)*p**(a+b-2*k) for k in range(min(a,b)+1))
 def moment(x):
  return prod(sqrt(comb(n,i))*v**i for i,v in zip(x,t))
 A=np.array([[prod(cross(i,j,v) for i,j,v in zip(x,y,t)) for y in words] for x in words])
 assert np.max(abs(A-A.T))<1e-9
 h=np.array(list(map(moment,words)))
 G=A[2:,2:]-A[2:,:2]@np.linalg.solve(A[:2,:2],A[:2,2:])
 q=h[2:]-A[2:,:2]@np.linalg.solve(A[:2,:2],h[:2])
 w=h[2:]
 full=q@np.linalg.solve(G,q)
 weighted=(q@w)**2/(w@G@w)
 limit=2*u**3/(3*(1+u)*(1+4*u+3*u*u+2*u**3/3))
 assert 0<weighted<=full+1e-12
 return dict(m=m,u=u,ratio=ratio,full=full,weighted=weighted,limit=limit,gap=full-weighted,scaled=(full-weighted)/max(t)**4)
if __name__=="__main__":
 old={(int(z['m']),int(z['ratio'])):float(z['weighted']) for z in tab('grow')}
 rows=[compute(2**k,u,r) for k,u,r in product(range(3,17),[.25,1.,4.],[1,2,4])]
 assert max(abs(z['weighted']-old[z['m'],z['ratio']]) for z in rows if z['u']==1 and z['m']<=1024)<1e-10
 save('limit',rows)
