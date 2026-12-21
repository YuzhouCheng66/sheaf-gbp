"""Nested covariance ablation. Extend off-block detail while preserving all coarse moments."""
from loomcore import *
G=np.array([0.,1/16,1/8,1/4,1/2,1.])
def base(Y):
 return fit(Y,key,16,'half','split')
def nested(Y,M):
 H=block_diag(*M['H']);P=block_diag(*M['B'])@H.T
 X=Y-Y.mean(0);S=X.T@X/len(X)
 E=S-P@S@P.T;E-=block_diag(*diagblock(E,16,10))
 gap=np.abs(H.T@E@H).max();assert gap<1.e-9
 L=np.linalg.cholesky(M['L']);V=np.linalg.solve(L,E)
 a=.98/max(.98,-np.linalg.eigvalsh(np.linalg.solve(L,V.T))[0])
 D=a*E;np.linalg.cholesky(M['L']+D)
 return [dict(mu=M['mu'],L=M['L']+t*D) for t in G],a,gap
def path(Y,Z,C,T):
 m=base(Y);models,_,_=nested(Y,m)
 A=design(m,C,T,40);out=[]
 for model in models:
  B=design(model,C,T,40)
  out.append([np.square(form(model,Q,T)(Z)-Z[:,T]).mean() for Q in (A,B)])
 return np.array(out)
def run(job):
 b,n=job;Y=bits(train[b,:n]);C,T=np.flatnonzero(mask[b]),np.flatnonzero(~mask[b])
 def validate():
  losses=0
  for j in range(4):
   v=np.arange(n)//(n//4)==j;losses=losses+path(Y[~v],Y[v],C,T)
  return losses.argmin(0)
 ix,cvt=measure(validate)
 (M,dt)=measure(lambda:base(Y),3)
 (D,a,gap),nt=measure(lambda:nested(Y,M),3)
 A=design(M,C,T,40);Z=bits(test[b]);y=Z[:,T]
 if n==64:assert np.array_equal(A,plans[b])
 loss=lambda m,Q:np.mean((form(m,Q,T)(Z)-y)**2)
 r0=loss(M,A);rows=[]
 def add(m,P,t,g=-1):
  Q=design(P,C,T,40);r=loss(P,Q);same=loss(P,A);cross=loss(M,Q)
  read=.5*(same-r0+r-cross);plan=.5*(cross-r0+r-same)
  assert abs(r-r0-read-plan)<1e-12
  rows.append(dict(rep=b,n=n,method=m,base=r0,own=r,same=same,cross=cross,read=read,plan=plan,changed=len(set(Q)-set(A)),cap=a,gap=gap,fit_s=t,base_s=dt,augment_s=nt,cv_s=cvt,own_j=ix[1],same_j=ix[0],step=g))
 for j,P in enumerate(D):add('a'+str(j),P,dt+(nt if j else 0.),G[j])
 if n==64:
  def scramble():
   rng=np.random.default_rng(572831+b);idx=np.arange(len(key))
   for z in [-1,1]:
    mask=key==z;idx[mask]=rng.permutation(idx[mask])
   inv=idx.argsort();U=base(Y[:,idx])
   return dict(mu=U['mu'][inv],L=U['L'][np.ix_(inv,inv)])
  def fast():
   return dict(mu=pc.location(Y)[0],L=oas(Y)[0]+1.e-7*np.eye(Y.shape[1]))
  for m in ['scramble','first','oas','pool','dense']:
   call=scramble if m=='scramble'else fast if m=='dense'else lambda:fit(Y,key,16,'half',m)
   P,t=measure(call,5);add(m,P,t)
 return rows
if __name__=='__main__':
 train,_,mask,key=panel();test=panel('eval')[0];plans=planmap()
 collect('nest',[(b,n)for b in range(len(train)) for n in [64,128,256]],run)
