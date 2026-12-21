"""Conditioning of low-degree calibration. Reads the sealed synthetic cases."""
from prismtree import *
def run(row):
 m,b,q,e,tid,rep=[int(row[k])for k in ('m','b','q','e','topology_id','rep')]
 r=b+q
 name,_,edges=list(shapes(m))[tid];assert name==row['topology']
 J,h,mid=[np.fromstring(row[k],sep=' ') for k in ('J','h','mid')]
 J=J.reshape(-1,2);n=m+b;x=spins(n)
 a,c=np.array(edges).T
 eta=mid+x[:,a]*J[:,0]+x[:,c]*J[:,1]
 logp=x@h+np.logaddexp(eta,-eta).sum(1)
 p=np.exp(logp-logp.max());p/=p.sum()
 y=postmean(np.c_[x[:,m:],np.tanh(eta)],p,m,b)
 z=x[::(1<<b),:m];w=np.sqrt(p.reshape(1<<m,-1).sum(1))[:,None]
 A=np.c_[np.ones(len(z)),z];Q=np.linalg.qr(A*w)[0]
 rem=lambda X:w*X-Q@(Q.T@(w*X))
 R=rem(y);U,s,_=np.linalg.svd(R,full_matrices=False);U=U[:,:r]
 assert nr(s)==r and abs((s*s).sum()/y.shape[1]-float(row['affine_mse']))<1.e-10
 terms=list(combinations(range(m),2))+list(combinations(range(m),3))
 F=rem(np.stack([z[:,v].prod(1) for v in terms],1))
 idx=[terms.index(tuple(sorted(j)))for j in sparse_terms(m,adjacency(n,edges),0)]
 k=len(idx)
 def greedy():
  X=F.copy();J=[]
  for _ in idx:
   gains=np.sum((X.T@U)**2,1)/(X*X).sum(0).clip(1.e-19);gains[J]=-1
   i=int(gains.argmax());v=X[:,i]/np.linalg.norm(X[:,i])
   X-=np.outer(v,v@X);J.append(i)
  return J
 a2=1/(4*r*np.square(U/w).sum(1).max())
 rng=np.random.default_rng([84615,m,tid,rep])
 arms=[('direct',None),('witness',idx),('greedy',greedy()),('cubic',np.arange(len(terms)))]
 arms.extend([('random',rng.permutation(len(terms))[:k])for _ in range(8)])
 for j,(arm,I) in enumerate(arms):
  V=U if I is None else np.linalg.qr(F[:,I])[0]
  T=V.T@U
  d=np.zeros(r);sp=sv(T);d[:len(sp)]=np.minimum(1.,sp**2)
  assert arm not in ('cubic','direct','witness') or d.min()>1.e-22
  recovered=np.sum((V.T@R)**2)/np.sum(R**2)
  if arm in ['witness','cubic']:assert abs(recovered-float(row[('sparse' if arm=='witness' else 'all')+'_fraction']))<1.e-8
  item={k:row[k]for k in 'm topology rep mode'.split()}
  item.update(arm=arm,draw=max(0,j-4),rank=r,terms=len(V.T),a2=a2,minimum=d.min(),overlap=d.mean(),fraction=recovered,spectrum=vec(d))
  for factor,code in [(.1,'p1'),(1,'1'),(10,'10'),(100,'100')]:
   n=int(np.ceil(factor/a2));loss=(1-a2*d)/(1+(n-1)*a2*d)
   item['n'+code]=n;item['latent'+code]=loss.mean();item['deploy'+code]=(1-d+d*loss).mean()
   # Verify with a matrix-valued Hessian calculation in the original basis.
   M=n*a2*np.linalg.solve(np.eye(r)+(n-1)*a2*(T.T@T),T.T)
   L=M@T
   v=r*a2-2*a2*np.trace(L)+(1-1/n)*a2*np.sum(L*L)+np.sum(M*M)/n
   assert abs(v/(r*a2)-loss.mean())<1.e-9
  yield item
if __name__=='__main__':
 with OUT.open()as f:data=list(csv.DictReader(f))
 rows=[a for z in data if int(z['expected'])for a in run(z)]
 assert len(rows)==5472
 with Path('results/shift/prism-angles.csv').open('x')as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 print('angles',len(rows),flush=True)
