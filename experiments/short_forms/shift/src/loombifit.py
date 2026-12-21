from loomscore import *
import loomstyle as sty
def run(b):
 Y=bits(train[b,:64]);C,T=np.flatnonzero(mask[b]),np.flatnonzero(~mask[b]);jobs=[]
 for m in ('style','signed'):
  M,ft=measure(lambda:sty.fit(Y,key,signed=m=='signed'))
  assert M['converged']
  (mu,K),dt=measure(lambda:sty.moments(M),3)
  np.linalg.cholesky(K)
  A,d=measure(lambda:pc.fullseq(K,C,T,40)[0],5)
  for pol,Q in [(m,A),('split',orders[b])]:
   cache,pt=measure(lambda:sty.prepare(M,Q,T),3)
   jobs.append((m,pol,Q,ft,dt+d if pol==m else 0.,pt,cache,M['pg'],M['nit']))
 Z=bits(test[b])
 return [score(b,m,pol,A,T,Z,lambda x:sty.predict(x,cache),ft,dt,pt,sum(a.nbytes for a in cache),pg,nit)for m,pol,A,ft,dt,pt,cache,pg,nit in jobs]
if __name__=='__main__':
 if c.rank==0:
  e=sty.synthetic();print(e);assert max(e.values())<1.e-5
 c.Barrier()
 train,_,mask,key=panel();orders=planmap();test=panel('eval')[0]
 collect('bifit',range(len(train)),run)
