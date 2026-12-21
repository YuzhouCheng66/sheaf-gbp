from larchcap import *
@lru_cache(None)
def tests():
 f=ct.CDLL(os.environ['SAFE_SO']).safe
 V=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS');I=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
 f.argtypes=[V,ct.c_int,I,ct.c_int,V,V,V,V,V,V];f.restype=ct.c_double
 return f
def edge(x,u,d,I):
 t=perf_counter();n=np.zeros(len(d));s=n.copy();log=[]
 for l in range(0,len(x),128):
  h=min(l+128,len(x))
  r=s/np.maximum(1,n)+np.sqrt(2*np.log(l+2)/np.maximum(1,n))
  p=assign(np.where(d>0,-r,np.inf))
  e,z,y=draw2(p,u[l:h,0],x[l:h],I)
  n+=np.bincount(e,minlength=len(d));s+=np.bincount(e,weights=z,minlength=len(d))
  log.append((l,h,p))
 return log,perf_counter()-t
def one(x,d,q,u,R,H,tag,task,src,tape):
 N=len(x);M=N-H;I=sets(12);b,w=tangent(d,q)
 t=perf_counter();path=np.empty((M,5));c=min(.5,np.sqrt((1/w-1)/M))
 sec=call()(x[H:],M,12,I.astype(np.int32),len(d),q,b,u[H:],w,0,c,0.,path)
 assert sec>=0 and np.all(d[path[:,4].astype(int)]>0)
 a=np.ascontiguousarray(R[H:]@d);y=np.ascontiguousarray(R[H:]@q)
 res=np.empty(12)
 assert tests()(x[H:],M,I.astype(np.int32),len(d),d,q,u[H:],a,y,res)>0
 pop=(R.mean(0)@(d-q))*M/N
 B=((1/w-1)/c+c*M/(1-c))/(4*N)
 obs=dict(task=task,source=src,draw=tape,N=N,H=H,study=tag,weight=w,base=(R@d).mean(),pure=(a-y).sum()/N,alg=(path[:,0]-w)@(a-y)/(N*(1-w)),bound=B,cert=max(0,pop-B),pop=pop,sec=sec,score=-1.,scoresec=-1.)
 for j,k in enumerate(['ucb','cons5','cons20','gate']):
  obs[k]=res[3*j]/N;obs[k+'mass']=res[3*j+1]/M;obs[k+'sec']=res[3*j+2]
 if src==task and tag=='main':
  log,z=edge(x[H:],u[H:],d,I)
  obs['score']=sum(R[H+l:H+h].sum(0)@(d-p)for l,h,p in log)/N;obs['scoresec']=z
 return obs
def process(j):
 info,X,d=extra(j);I=sets(12);N=len(X);t=info['task']
 R,ref=reference(X,d);out=[]
 for tape in range(32):
  rng=np.random.default_rng(8200000+j*1000+tape)
  ix=rng.permutation(N);x=np.ascontiguousarray(X[ix]);u=rng.uniform(size=(N,3))
  for tag,H in [('short',min(32,N//4)),('main',min(1024,N//4)),('long',N//2)]:
   q,_=propose(x[:H],d,u[:H,0],I)
   out.append(one(x,d,q,u,R[ix],H,tag,t,t,tape))
 z=[]
 for tape in range(16):
  rng=np.random.default_rng(9100000+j*1000+tape);ix=rng.permutation(N)[:1024]
  q,_=propose(X[ix],d,rng.random(len(ix)),I)
  z.append(q)
 base=Path(os.environ['TMPDIR'])
 np.savez(base/('pilot%d.npz'%j),X=X,d=d,Q=np.array(z))
 print(j,'fit',flush=True);return out
def cross(j):
 base=Path(os.environ['TMPDIR'])
 t=WT[j];z=np.load(base/('pilot%d.npz'%j));X=z['X'];d=z['d'];N=len(X)
 R,ref=reference(X,d);out=[]
 bank=[np.load(base/('pilot%d.npz'%k))['Q']for k in range(27)]
 for tape in range(16):
  rng=np.random.default_rng(9200000+j*1000+tape);ix=rng.permutation(N)
  x=np.ascontiguousarray(X[ix]);u=rng.uniform(size=(N,3));r=R[ix]
  for k in range(27):
   if j!=k:out.append(one(x,d,bank[k][tape],u,r,0,'away',t,WT[k],tape))
 print(j,'done',flush=True);return out
if __name__=='__main__':
 i,n=map(int,sys.argv[1:3]);tag=sys.argv[3]
 f=process if tag=='safe'else cross
 save(tag+str(i),[r for j in range(i,27,n)for r in f(j)])
