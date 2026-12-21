from iriscommon import *
NAMES='base bank local localmean local02 local20 poolmean pool02 pool20 imitate'.split()
def putj(tag,x):
 with open('results/shift/jade-'+tag+'.csv','x')as f:
  w=csv.DictWriter(f,fieldnames=list(x[0]));w.writeheader();w.writerows(x)
def dll(path):
 lib=bind(path)
 for n,sz in [('trial',7),('online',5)]:
  getattr(lib,n).argtypes=[ct.c_int,ct.c_int]+[ct.c_void_p]*sz
 return lib
def call(fn,n,d,*a):
 assert all(v.flags['C_CONTIGUOUS']and v.dtype in (np.int32,np.float64)for v in a)
 assert fn(d,n,*(ct.c_void_p(z.ctypes.data)for z in a))==0
def sq(x):return (x*x).sum(-1)
def index6(x):return x@(1<<np.arange(5,-1,-1))
def ix(x):return (x[:,None]+8) >> np.array([2,1,0])
IX=ix(np.arange(8)); PFX=np.arange(16)
def labels(x):
 b=np.column_stack([((x+8)>>i)for i in (2,1,0)])
 return b
def encode(lib,train):
 x,y=[np.concatenate(z)for z in zip(*train)]
 L,*_=coder(lib,x,y-y.mean(0)+2.)
 return lambda seq:[(L[index6(x)],y)for x,y in seq]
def mass(seq):
 q=np.zeros((16,8))
 for w,y in seq:
  for j in range(3):np.add.at(q,((w[:-1]+8)>>j,w[1:]),1./3)
 return q
def oracle(P,a):
 # Maximum fixed history-conditional squared-error improvement over this table, same average.
 U=a[:,IX,:];total=0.
 for j in [0,1]:
  B=np.eye(2<<j)[np.arange(8)>>(2-j)]
  z=(U[:,:,j+1:].sum(2)-(2-j)*U[:,:,j])/(3.-j)
  f=np.einsum('hw,wi,hwd->hid',P,B,z)
  total+=((3-j)/(3.*(2-j)))*(sq(f)/np.maximum(P@B,1.e-20)).sum()
 return total/P.sum()
def caps(a):
 U=a[2:,IX,:]
 return np.array([max(sq((U[:,:,k]-U[:,:,j])*(2-j)/(3.-j)).max()for k in range(j+1,3)) for j in [0,1]])
def model(seq):
 w,y=[np.concatenate(z)for z in zip(*seq)];d=y.shape[1]
 mu=y.mean(0);A=dec(w,y-mu)+mu
 old=np.broadcast_to(A,(16,16,d)).copy()
 q=mass(seq)
 stat=np.zeros((16,8,d));two=np.zeros((256,8,d+1))
 for w,y in seq:
  for j in range(3):
   h=(w[:-1]+8)>>j
   np.add.at(stat,(h,w[1:]),y[1:]/3.)
   for k in range(3):
    idx=h[1:]+16*((w[:-2]+8)>>k)
    np.add.at(two,(idx,w[2:]),np.column_stack([np.ones(len(idx)),y[2:]])/9.)
 reg=old.copy();base=old.copy();aff=old.copy()
 prev=np.array([[((i>>(int(i).bit_length()-2-j))&1)if i>=(2<<j)else 0 for j in range(3)]for i in range(16)])
 for j in [0,1,2]:
  B=np.eye(2<<j)[np.arange(8)>>(2-j)]
  N=(q@B)[:,:,None];S=np.einsum('hwv,wi->hiv',stat,B)
  r=slice(2<<j,4<<j)
  base[:,r]=np.where(N>1.e-12,S/np.maximum(N,1.e-30),old[:,r])
  reg[:,r]=(S+5*old[:,r])/(5+N)
  X=np.column_stack([np.repeat(np.column_stack([np.ones(16),prev,PFX>=4,PFX>=8]),8,axis=0),np.tile(prev[8:,:j+1],(16,1))])
  penalty=np.eye(X.shape[1]);penalty[0,0]=0
  b=np.linalg.solve((X.T*q.ravel())@X+penalty,X.T@stat.reshape(-1,d))
  aff[:,r]=(X@b).reshape(16,8,d)[:,::(4>>j)]
 assert oracle(q,base)<1e-12
 H=base[np.arange(256)%16].copy()
 for j in [0,1,2]:
  R=two.reshape(256,2<<j,-1,d+1).sum(2)
  r=slice(2<<j,4<<j);H[:,r]=(R[:,:,1:]+5*H[:,r])/(R[:,:,:1]+5)
 return dict(base=base,frozen=old,shrink=reg,affine=aff,two=H)
def assess(lib,desc,mdl,seq,seed,anchor='base',reps=12):
 a=mdl[anchor];cap=caps(a);n=sum(len(x)-1 for x,y in seq)
 o=np.zeros((reps,len(NAMES),5));times=[];dr=0.;controls={k:np.zeros((reps,4))for k in mdl if k!=anchor}
 rng=np.random.default_rng(int(seed)+391807)
 for w,y in seq:
  w=np.ascontiguousarray(w,dtype=np.int32);y=np.ascontiguousarray(y,dtype=float);T,d=y.shape
  K=rng.integers(1,4,(reps,T),dtype=np.int32);ep=(w[None,:]+8)>>(3-K)
  paths=IX[w[1:]];idx=np.arange(T-1);check=np.zeros_like(y);proxy=np.zeros_like(y)
  for r,k in enumerate(K):
   ep1=ep[r];h=ep1[:-1]
   for name,score in controls.items():
    u=h if name!='two'else h+16*np.r_[0,h[:-1]]
    e=sq(mdl[name][u[:,None],paths]-y[1:,None,:])
    score[r,:3]+=e.sum(0);score[r,3]+=e[idx,k[1:]-1].sum()
   call(lib.trial,T,d,a,cap,k,w,y,o[r],check)
   if r in (0,1,11):
    t=time.perf_counter();call(lib.online,T,d,a,cap,k,ep1,proxy)
    times.append(time.perf_counter()-t);dr=max(dr,abs(check-proxy).max())
 assert dr<1.e-10
 o/=n;raw=o[:,0,:3].mean(1)
 zero=8*np.log(4)*np.dot(cap,[.75,2.])*len(seq)/n
 meta=dict(**desc,anchor=anchor,n=n,segments=len(seq),reps=reps,room=oracle(mass(seq),a),bound=zero,us=sum(times)*1.e6/(3*n),replay=dr)
 for m,name in enumerate(NAMES+list(controls)):
  if name in controls:
   mat=controls[name]/n;err=0.
  else:
   mat=o[:,m];err=max(abs(mat[:,:3].mean(1)-raw-mat[:,4]))
   if name!='imitate':assert err<1e-8
  rep=mat[:,:3].mean(1);gain=raw-rep
  yield dict(**meta,method=name if name!='base'else 'fixed',loss=rep.mean(),saved=gain.mean(),mc=gain.std(ddof=1)/np.sqrt(reps),real=mat[:,3].mean(),d1=mat[:,0].mean(),d2=mat[:,1].mean(),d3=mat[:,2].mean(),energyerr=err)
