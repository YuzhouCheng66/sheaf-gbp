from whisperbase import *
import branchvq as bv
sh,n=map(int,sys.argv[1:])
rows=[];bv.mc=4
for job in range(sh,48,n):
 dim,l,X,T=sample(job)
 for r in (1,2,3):
  bv.d=r;v=X[:,:,:r];u=T[:,:,:r]
  y=v.mean(1)*l/(l+.125);z=u.mean(1)*l/(l+.125)
  for model in ['raw','four','eight','rfour','reight']:
   rng=np.random.default_rng(271+job//12)
   start=time.perf_counter()
   leaf=bv.VQ(u[:,0],None if model=='raw' else u[:,0]*l/(1+l),rng)
   O=np.stack([np.linalg.qr(rng.normal(size=(r,r)))[0] for j in range(8)])if model.startswith('r')else np.array([np.eye(r)]*8)
   def decode(a):
    ix=leaf.apply(np.einsum('nid,idj->nij',a,O).reshape(-1,r)).reshape(-1,8)
    return ix,np.einsum('nij,idj->nid',leaf.out[ix],O)
   ix,A=decode(u);iy,B=decode(v)
   if model.endswith('four'):
    p=ix[:,::2];q=iy[:,::2];L=A[:,::2];V=B[:,::2]
   else:
    L=A.reshape(-1,4,2,r).mean(2);V=B.reshape(-1,4,2,r).mean(2)
    relay=bv.VQ(L.reshape(-1,r),None if model=='raw'else u.reshape(-1,2,r).mean(1)*l/(l+.5),rng)
    p=relay.apply(L.reshape(-1,r)).reshape(-1,4);q=relay.apply(V.reshape(-1,r)).reshape(-1,4)
    L=relay.out[p];V=relay.out[q]
   a=key(p);b=key(q)
   S=L.reshape(-1,4*r);G=V.reshape(-1,4*r)
   C=bv.fit(S,z);tr=S@C;te=G@C
   res=np.zeros_like(te)
   def save(head,k,pred):
    val,se=score(y,pred)
    rows.append(dict(job=job,d=dim,lam=l,rank=r,model=model,head=head,k=k+1,gain=val,ratio=val/oracle(l)[k],se=se,sec=time.perf_counter()-start))
   for k in range(4):
    code=bv.VQ(tr,None,rng)
    res+=code.predict(te-res);tr=tr-code.predict(tr)
    save('residual',k,res)
   p0=np.bincount(a,minlength=256)
   mu=np.stack([np.bincount(a,weights=t,minlength=256)for t in z.T],axis=1)/np.maximum(1,p0[:,None])
   centers,_=roots(mu,p0,rng)
   for k in range(4):save('tree',k,centers[k,b])
put('low'+str(sh),rows)
