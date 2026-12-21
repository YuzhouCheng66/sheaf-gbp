from loom2validate2 import *
def adversary(tag):
 tr=loadimg(tag,'train');te=loadimg(tag,'t10k')
 m=tr.mean(0);tr-=m
 l,U=np.linalg.eigh(tr.T@tr/len(tr));l=l[::-1].clip(min=0);U=U[:,::-1]
 D=len(l);v=l[0];B=64;a=l[:64];u=U[:,:64]
 P=(tr@u)**2;X=te-m;Y=(X@u)**2;del tr
 # Exact projected-coordinate upper bounds on the image box [0,1]^D.
 cap=np.maximum((np.maximum(u,0).sum(0)-m@u)**2,(np.minimum(u,0).sum(0)-m@u)**2)
 assert np.min(cap-Y.max(0))>=-1.e-7
 W=np.r_[1.,np.full(31,.5),np.zeros(32)]
 def meas(h,k):
  r=(np.arange(64)<k);return (v/(v+a*h))**2*r,(v*h*(a/(v+a*h))**2)@r
 K=[1,32];H=[energy(l,v,B,(np.arange(64)<k).astype(float))for k in K]
 def rec(b):
  fixed=energy(l,v,b,W);A=[];d=[]
  for h,k in zip(H,K):
   a0,g0=meas(fixed,k);a1,g1=meas(h,k)
   A.append((a0-a1)/D);d.append((g0-g1)/D)
  return np.array(A),np.array(d)
 end=next(b for b in range(B,257)if (rec(b)[0]@a+rec(b)[1]).mean()<=1.e-13)
 switches=[];coupling=[];rank=[]
 for b in sorted(set([B,B+1,end-1,end])):
  T,g=rec(b);c=T.mean(0);k0=g.mean();best=c@a+k0
  neg=-np.minimum(c,0)@a;pos=np.maximum(c,0)@a
  limit=best/(neg+pos) if best<=neg+pos else (best-pos)/neg if neg>1e-14 else np.inf
  for z in [0.,.01,.05,.1,1.]+([.99*limit,limit,1.01*limit]if 0<limit<1.e6 else []):
   altered=a*np.maximum(0.,1-z*np.sign(c))
   delta=c@altered+k0
   assert abs(delta-best+neg*z+pos*min(z,1.))<1.e-10
   switches.append(dict(kind=tag,b=b,cross=end,threshold=limit,radius=z,source=best,stress=delta,pos=pos,neg=neg,real=c@Y.mean(0)+k0))
  x=P@T.T+g;y=Y@T.T+g
  q0=x[:,0]-x[:,1];q=y[:,0]-y[:,1]
  # Optimal threshold from independent training data, no evaluation outcomes.
  eta=np.median(q0);shift=np.array([-eta/2,eta/2])
  score=(y+shift).min(1);score_fit=(x+shift).min(1)
  # A lower confidence bound via a product of independent nonnegative variables.
  floor=np.min(np.minimum(T,0)@cap+g+shift)
  width=max(score_fit.mean()-floor,1.e-12)
  anchors=floor-width*(10.**np.arange(-4.,6.))
  def bound(s,v0):
   assert np.all(s>v0)
   return np.exp(np.log(s-v0).mean()-np.log(8/.05)/len(s))+v0
  anchor=max(anchors,key=lambda a:bound(score_fit,a))
  worst=y[:,1].mean()+np.sort(q)[:len(y)//2].sum()/len(y)
  ceiling=y[:,1].mean()+np.sort(q)[len(y)//2:].sum()/len(y)
  assert abs(worst-(y+np.array([-.5,.5])*np.median(q)).min(1).mean())<1.e-9
  coupling.append(dict(kind=tag,b=b,train=best,independent=y.mean(),worst=worst,best=ceiling,frozen=score.mean(),eta=eta,anchor=anchor,floor=floor,
    lower=bound(score,anchor),primary=int(b in [64,65])))
 # Analyze KMNIST's adaptive-static exception. Relearn mean and readout, then basis, then energies.
 vmean=te.mean(0)
 Z=te-vmean;cov=Z.T@Z/len(te);E,V=np.linalg.eigh(cov);E=E[::-1];V=V[:,::-1]
 G=energy(l,v,B,W);theta=np.linalg.svd(U[:,:32].T@V[:,:32],compute_uv=False)
 A=unit(G,64)@u.T;K=A@cov@A.T+v*np.eye(64);C=A@cov
 vals=np.linalg.svd(np.linalg.solve(np.linalg.cholesky(K),C),compute_uv=False)**2
 full=value(E,v,energy(E,v,B,W),W)
 sq=np.mean(Z**2);fresh=np.mean((Z@u)**2,0)
 def frozen(vals):
  return sum((rr@vals+gg+vals[k:].sum())/2 for k in [1,32] for rr,gg in [meas(G,k)])
 # Add the energy outside the shared first 64 modes.
 old=np.mean(X**2)-Y.mean(0).sum()/D+frozen(Y.mean(0))/D
 intercept=sq-fresh.sum()/D+frozen(fresh)/D
 rank.append(dict(kind=tag,trained=old,recentered=intercept,readout=sq-(W@vals)/D,rotate=sq-value(E,v,G,W)/D,refit=sq-full/D,overlap=np.mean(theta**2)))
 return switches,coupling,rank
if __name__=='__main__':
 i=int(sys.argv[1]);res=adversary(['mnist','fashion','kmnist','cifar'][i])
 for name,rows in zip(['switch','couple','rotation'],res):save(name+str(i),rows)
