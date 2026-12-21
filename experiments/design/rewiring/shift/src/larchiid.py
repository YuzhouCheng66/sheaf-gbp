from larchcap import *
def fit(j):
 info,X,d=extra(j);I=sets(12);N=len(X);z=[]
 for tape in range(16):
  rng=np.random.default_rng(9100000+j*1000+tape);ix=rng.permutation(N)[:1024]
  q,_=propose(X[ix],d,rng.random(len(ix)),I);z.append(q)
 np.savez(Path(os.environ['TMPDIR'])/('pilot%d.npz'%j),X=X,d=d,Q=np.array(z))
def cross(j):
 base=Path(os.environ['TMPDIR']);I=sets(12).astype(np.int32)
 t=WT[j];z=np.load(base/('pilot%d.npz'%j));X=z['X'];d=z['d'];N=len(X)
 R,ref=reference(X,d);out=[]
 bank=[np.load(base/('pilot%d.npz'%k))['Q']for k in range(27)]
 path=np.empty((N,5));future=np.arange(N-1,-1,-1,dtype=float)
 for tape in range(16):
  plans=[]
  for k in range(27):
   if j!=k:
    q=bank[k][tape];b,w=tangent(d,q);c=min(.5,np.sqrt((1/w-1)/N))
    plans.append((k,q,b,w,c,-4*R@(q-b)))
  agg=np.zeros((27,2,4))
  for rep in range(16):
   for l in range(2):
    rng=np.random.default_rng(13000000+10000*j+100*tape+2*rep+l)
    ix=rng.permutation(N)if l else rng.integers(0,N,N)
    x=np.ascontiguousarray(X[ix]);u=rng.uniform(size=(N,3))
    for k,q,b,w,c,y in plans:
     assert call()(x,N,12,I,len(d),q,b,u,w,0,c,0.,path)>=0
     J=path[:,2];h=path[:,0]-w
     if l:
      r=y[ix];z=r[::-1].cumsum()[::-1]/(future+1)
      v=np.maximum(0.,(r[::-1]**2).cumsum()[::-1]/(future+1)-z*z)
      gain=h@r/(4*N);pred=J@(future*z*z-v)/(4*N)
     else:
      gain=h.sum()*y.mean()/(4*N);pred=(J@future)*(y.mean()**2)/(4*N)
     agg[k,l]+=np.array([gain,pred,gain*gain,float(gain<0)])/16
  for k,q,b,w,c,y in plans:
   for l in range(2):
    g,p,v,f=agg[k,l];out.append(dict(task=t,source=WT[k],draw=tape,stream=['iid','shuffle'][l],N=N,gain=g,drift=p,moment=v,loss=f,reps=16,pure=(1-w)*y.mean()/4))
 print(j,'done',flush=True);return out
if __name__=='__main__':
 i,n=map(int,sys.argv[1:3]);tag=sys.argv[3]
 if tag=='fit':
  for j in range(i,27,n):fit(j)
 else:save('iid'+str(i),[r for j in range(i,27,n)for r in cross(j)])
