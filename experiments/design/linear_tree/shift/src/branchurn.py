from branchbase import sys,put
from branchurnsolver import *
from loom2probe import _records,_load
sh,workers=map(int,sys.argv[1:])
rows=[];audit=[];D=8;R=64
def model(t,v,truth,mode,kind,name,seed):
 mu=t.mean((0,2));Y=t.mean(2);eps=(Y*(1-Y)).mean(0)
 s=np.maximum(.01,eps)**.5
 Z=(Y-mu)/s;K=Z.T@Z/len(t)
 a,Q=np.linalg.eigh(K);a=a[::-1];Q=Q[:,::-1]
 l=np.maximum(.001,a)
 target=truth.mean(2);b=(target-mu)/s
 N=len(v);rng=np.random.default_rng(seed)
 h=rng.integers(v.shape[-1],size=(R,N,D,D))
 bits=v[np.arange(N)[None,:,None,None],np.arange(D)[None,None,None,:],h]
 X=((bits-mu)/s)@Q
 meta=dict(kind=kind,unit=name,mode=mode,n=N)
 base=np.mean(b*b)
 def save(topo,m,k,z):
  u=z@Q.T;loss=(u-b)**2
  rows.append(dict(**meta,topo=topo,name=m,k=k,mse=loss.mean(),gain=base-loss.mean(),base=base,raw=(loss*s**2).mean(),clip=((np.clip(mu+u*s,0,1)-target)**2).mean()))
 def quant(z,rms):
  f=4*rms/127
  return np.rint(z/f).clip(-127,127).astype(np.int8)*f
 for shape,gs in [('equal',[2,2,2,2]),('skew',[5,1,1,1])]:
  leaf=[Node(1,idx=i,tau=1.)for i in range(D)]
  cuts=np.cumsum([0]+gs)
  e=Node(D,[Node(1,leaf[i:j])for i,j in zip(cuts,cuts[1:])])
  info,r,A=fit(e.mass,l)
  audit.append(dict(**meta,topo=shape,floors=sum(eps<.01),priorfloor=sum(a<.001),**info))
  sp=[('robust',r),('full',A[-1]),('axes',e.mass),('common',np.array([8.,0,0,0]))]+[('informed',x)for x in A]
  for j,(method,x) in enumerate(sp):
   V=np.eye(8,4)*np.sqrt(x)
   U=schur(V,np.array(gs))/np.sqrt(gs)
   assert np.linalg.norm(U@np.diag(gs)@U.T-V@V.T)<1e-8
   M=np.repeat(U,gs,axis=1)
   # actual leaf, relay and collector transmissions (information form)
   z=(X*M.T).sum(-1);relay=np.add.reduceat(z,cuts[:-1],axis=2)
   h=relay@U[:4].T
   q=quant(z,np.sqrt(1+(l[:,None]*M**2).sum(0)))
   w=np.add.reduceat(q,cuts[:-1],axis=2)
   v0=np.array(gs);st=np.sqrt(v0+v0**2*(l[:,None]*U**2).sum(0))
   w=quant(w,st)
   hq=quant(w@U[:4].T,np.sqrt(np.maximum(x+l[:4]*x*x,1e-15)))
   H=l[:4]/(1+l[:4]*x)
   for k in ([j-3]if method=='informed' else range(1,5)):
    for tag,msg in [('',h),('-i8',hq)]:
     pred=np.zeros((R,N,D));pred[:,:,:k]=msg[:,:,:k]*H[:k]
     save(shape,method+tag,k,pred)
  packed=np.packbits(bits.astype(np.uint8),axis=-1)
  assert packed.shape==(R,N,D,1)
  rel=packed[:,:,cuts[:-1]]
  for k in range(1,5):
   obs=(np.unpackbits(rel[:,:,:k],axis=-1)-mu)/s
   save(shape,'pack',k,((obs@Q).sum(2)*l)/(1+k*l))
   save(shape,'all',k,X.sum(2)*l/(1+D*l))
   save(shape,'naive',k,X.mean(2))
for kind in ['prompt','tau']:
 for i,row in enumerate(_records(kind)):
  if i%workers!=sh:continue
  a,c,_,ids=_load(row,'fit');b,cc,_,ii=_load(row,'eval')
  assert not ids&ii and np.array_equal(c,cc)
  if kind=='prompt':a=a[:,c,:];b=b[:,c,:]
  m=a.shape[-1]//2
  for j,(u,v,y)in enumerate([(a,b,b),(a[:,:,:m],b[:,:,:m],b[:,:,m:])]):
   model(u,v,y,j,kind,row['name'],76366+i+591*j)
put('urn'+str(sh),rows);put('check'+str(sh),audit)
