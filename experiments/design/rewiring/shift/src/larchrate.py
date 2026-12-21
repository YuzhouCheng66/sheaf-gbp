from larchdiag import *
@lru_cache(None)
def call():
 lib=ct.CDLL(os.environ['RATE_SO']);line=lib.line
 V=np.ctypeslib.ndpointer(dtype=np.float64,flags="C_CONTIGUOUS")
 Y=np.ctypeslib.ndpointer(dtype=np.int32,flags="C_CONTIGUOUS")
 line.argtypes=[V,ct.c_int,ct.c_int,Y,ct.c_int,V,V,V,ct.c_double,ct.c_int,ct.c_double,ct.c_double,V]
 line.restype=ct.c_double
 return line
def matchcontrol(x,I,d,u,R,mode,H):
 prior=d if mode in ('inside','unmasked')else .7*d+.3/len(d)
 plan=[0,H,len(x)]if mode in ('one','unmasked')else [0]+[s for s in [512,1024,2048,4096,8192]if s<len(x)]+[len(x)]
 t=perf_counter();p=prior;count=np.zeros(len(d));tot=count.copy();log=[]
 for l,h in zip(plan,plan[1:]):
  if l:
   mu=(tot+8*tot.sum()/l)/(count+8)
   cand=assign(np.where((mode!='inside')|(d>0),-mu,np.inf))
   f=0 if len(plan)==3 and mode in ('one','unmasked')else max(.1,512/(l+512))
   p=f*prior+(1-f)*cand
  e,r,y=draw2(p,u[l:h],x[l:h],I)
  count+=np.bincount(e,minlength=len(d));tot+=np.bincount(e,weights=r,minlength=len(d))
  log.append((l,h,p))
 sec=perf_counter()-t
 return sum((R[l:h].sum(0)@p)for l,h,p in log)/len(x),sec,sum((h-l)*p[d==0].sum()for l,h,p in log)/len(x)
def rate(j):
 info,X,d=cached(j);N=len(X);H=min(N//4,1024);M=N-H
 I=sets(12);R,refs=reference(X,d);rows=[]
 for law in (['shuffle','iid','fixed']if j<72 else ['shuffle','iid']):
  for tape in range(24 if j<72 else 128):
   seed=(992889+j*100 if j<72 else 4100000+(j-72)*1000)+tape
   gen=np.random.default_rng(seed)
   idx=(gen.integers(0,N,N)if law=='iid'else gen.permutation(N)if law=='shuffle'else np.arange(N))
   x=np.ascontiguousarray(X[idx]);U=gen.uniform(size=(N,3));u=U[:,0]
   t=perf_counter();e,r,y=draw2(d,u[:H],x[:H],I)
   count=np.bincount(e,minlength=len(d));tot=np.bincount(e,weights=r,minlength=len(d))
   q=assign(np.where(d>0,-(tot+8*r.mean())/(count+8),np.inf));b,w=tangent(d,q)
   vv=np.bincount(e,weights=r*r,minlength=len(d))
   sv=(vv+8*(r*r).mean())/(count+8)
   a=min(.5,np.sqrt((1/w-1)/M))
   v=max(q@sv,b@sv,1.e-8);c=min(.5,np.sqrt((1/w-1)/(M*v)))
   base=r.mean();prep=perf_counter()-t
   Y=R[idx]if law!='iid'else np.broadcast_to(R.mean(0),R.shape)
   delta=-4*(Y[H:]@(q-b))
   meta0=dict(**info,stream=law,draw=tape,N=N,H=H,**refs,start=w,variance=v,prep=prep)
   for name,mode,rr in [('bound',0,a),('plug',0,c),('center',1,c),('fast',1,min(.5,3*c)),('constant',2,.01),('barrier',3,min(.5,4*c))]:
    z=np.empty((M,5))
    sec=call()(x[H:],M,12,I.astype(np.int32),len(d),q,b,U[H:],w,mode,rr,base,z)
    assert sec>=0 and np.all(d[z[:,4].astype(int)]>0)
    gain=(z[:,0]-w)@delta/(4*N)
    rows.append(dict(**meta0,method=name,risk=refs['base']-gain,gain=gain,sec=sec,off=0,rate=rr,wt=z[:,0].mean()))
   for name in ['inside','legacy','one','unmasked']:
    val,sec,off=matchcontrol(x,I,d,u,Y,name,H)
    rows.append(dict(**meta0,method=name,risk=val,gain=refs['base']-val,sec=sec,off=off,rate=-1,wt=-1))
 print(j,'done',flush=True)
 return rows
if __name__=='__main__':
 i,n=map(int,sys.argv[1:]);save('rate'+str(i),[r for j in range(i,91,n)for r in rate(j)])
