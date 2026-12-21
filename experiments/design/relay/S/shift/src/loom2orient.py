"""Block orientation minimax and verifiable upper certificate."""
from loom2minimax import *
def solve(d,v,b):
 B=d
 i=np.arange(1,d+1);j=(i-1)//b
 n=np.bincount(j);p=len(n)
 C=np.eye(p)[j].cumsum(0)
 optimum=i*B/(B+v*i)
 D=C/optimum[:,None]
 # dual active adversary distribution on the normalized prefix constraints
 def dual(w):
  g=w@D/n
  order=np.argsort(-g)
  R=np.sqrt(np.maximum(g,0.))
  den=(n[order]*R[order]).cumsum()
  L=np.min((B+v*np.cumsum(n[order]))/np.maximum(den,1.e-30))
  x=np.maximum(0.,L*R-v)
  y=D@(x/(v+x))
  return w@y,y,x,g
 out=minimize(lambda w:dual(w)[0],np.ones(d)/d,jac=lambda w:dual(w)[1],method='SLSQP',
           bounds=[(0.,1.)]*d,constraints=[dict(type='eq',fun=lambda w:w.sum()-1)],options={'ftol':1e-13,'maxiter':2000})
 w=out.x.clip(0);w=w/w.sum()
 ub,y,x,g=dual(w)
 # directly check optimality against the supporting tangent of every block
 ub2=ub+(B*np.max(g*v/(v+x)**2)-np.sum(n*x*g*v/(v+x)**2))
 lo=y.min()
 assert abs(x@n-B)<1.e-7 and -1.e-9<=ub2-lo<1.e-5,(d,v,b,lo,ub2)
 if b==1:assert abs(lo-minimax(np.ones(d),v,B)[3]['alpha'])<1.e-5
 if b==d:assert abs(lo-(B+v)/(B+d*v))<1.e-6
 return dict(d=d,noise=v,block=b,lower=lo,upper=ub2,gap=ub2-lo,
   h=' '.join(map(str,x)),w=' '.join(map(str,w)))
if __name__=='__main__':
 save('orient',[solve(d,v,b)for d in (4,8,16,32,64)for v in (1.,4.,16.)for b in (1,2,4,8,16,32,64)if b<=d])
