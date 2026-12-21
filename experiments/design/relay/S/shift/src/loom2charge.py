from loom2flag import *
from collections import defaultdict
def audit(f):
 data=prep(f);B=16;v=4.;n=1200;results=[];metrics=defaultdict(list)
 for j,Z in data.items():
  d=min(16,Z.shape[1]);l,U=eig(Z[:n].T@Z[:n]/n)
  X=Z@U[:,:d]/np.sqrt(l[:d])
  Y=[y/np.sqrt(5*y.shape[1])for g,y in data.items()if g!=j]
  T=[X[:n].T@y[:n]/n for y in Y]
  _,V=eig(sum(t@t.T for t in T))
  h0=minimax(np.ones(d),v,B)[0]
  for name,h in [('aligned',h0),('reverse',h0[::-1]),('flat',np.full(d,B/d))]:
   A=unit(h,B)@V.T
   L=np.linalg.cholesky(A@A.T+v*np.eye(B))
   D=[np.linalg.solve(L,A@t)for t in T]
   _,Q=eig(sum(t@t.T for t in D))
   for b in [0,1,2,3,4,10]:
    value=np.zeros(len(Z)-n)
    for t,y in zip(D,Y):
     P=Q[:,:b]if b else eig(t@t.T)[1][:,:2]
     coef=np.linalg.solve(L.T,P@(P.T@t))
     value+=((X[n:]@A.T@coef-y[n:])**2).sum(1)+v*(coef*coef).sum()
    metrics[name,b].append(value)
 for name in ['aligned','reverse','flat']:
  def obs(b):return np.mean(metrics[name,b],axis=0)
  original=next(r for r in csv.DictReader((R/('loom2-cross'+str(f)+'.csv')).open())if r['order']==name)
  for b,field in [(0,'wide_direct'),(2,'narrow_copy')]:
   assert abs(obs(b).mean()-float(original[field]))<1.e-8
  for b in [1,2,3,4,10]:
   diff=obs(b)-obs(0);lo=hi=np.nan
   if not f:
    ids=np.random.default_rng(75519).integers(40,size=(5000,10,40))+40*np.arange(10)[None,:,None]
    lo,hi=np.quantile(diff[ids].mean(axis=(1,2)),[.025,.975])
   results.append(dict(fold=f,order=name,b=b,unicast=6*b,broadcast=2*b,directed_hops=20,directed=obs(0).mean(),shared=obs(b).mean(),gain=diff.mean(),lo=lo,hi=hi))
 return results
if __name__=='__main__':save('charge'+sys.argv[1],audit(int(sys.argv[1])))
