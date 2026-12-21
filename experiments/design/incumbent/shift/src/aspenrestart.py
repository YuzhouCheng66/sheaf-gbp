from aspenfactor import *
@lru_cache(None)
def playlog():
 a=ct.CDLL(os.environ['RE_SO']).collect
 a.argtypes=lib().play.argtypes;a.restype=ct.c_double
 return a
def trial(t,X,d,lab,j):
 N=len(X);I=sets(12).astype(np.int32);A=incidence(I)
 R,ref=reference(X,d);avg=R.mean(0);base=ref['base'];out=[]
 arm=np.empty(N,np.int32);y=np.empty(N);z=np.empty(N,np.int32)
 for tape in range(64):
  seed=51000000+1000*j+tape;g=np.random.default_rng(seed)
  ix=g.integers(0,N,N);u=g.random((N,3));order=g.permutation(8).astype(np.int32);o2=g.permutation(8).astype(np.int32)
  x=np.ascontiguousarray(X[ix]);f=np.random.default_rng(seed+30000000)
  start=perf_counter();Q=factor(f);dur=perf_counter()-start
  which=np.argmax(Q,axis=0)
  for c in (4,8):
   H=N//c;M=N-H
   for mode,name in [(0,'moss'),(2,'quarter')]:
    s=playlog()(x,H,12,I,len(d),Q,8,u,order,mode,1,z,y)
    E=z[:H];assert s>=0 and (d[E]>0).all()
    start=perf_counter()
    vals=(x[:H][np.arange(H),I[E,0]]-x[:H][np.arange(H),I[E,1]])**2
    ct0=np.bincount(E,minlength=len(d));tot=np.bincount(E,weights=vals,minlength=len(d))
    p=vals.mean();data=perf_counter()-start
    initial=(base-avg@Q.T)[which[E]].sum()
    for plan in ('fixed','pool8','pool2','vertex'):
     start=perf_counter();B=Q
     if plan!='fixed':
      w=8 if plan=='pool8'else 2
      pred=p
      if plan=='vertex':
       theta=np.linalg.solve(A.T@(ct0[:,None]*A)+2*np.eye(12),A.T@(tot-ct0*p))
       pred=p+A@theta
      mu=(tot-ct0*pred)/(ct0+w)
      B=layers(mu,d)
     fit=perf_counter()-start
     assert max(abs(B.mean(0)-d).max(),abs(B@A-1/6).max())<1.e-10
     sec=lib().play(x[H:],M,12,I,len(d),B,8,u[H:],o2,mode,1,arm,y)
     assert sec>=0 and arm[:M].min()>=0 and arm[:M].max()<8
     v=base-B@avg;gain=(initial+v[arm[:M]].sum())/N
     out.append(dict(group=lab,task=t,draw=tape,stream='iid',N=N,plan=plan+str(c),method=name,**ref,
      gain=gain,fit=dur+fit+(data if plan!='fixed'else 0),sec=s+sec,early=initial/H,best=max(v)))
 return out
if __name__=='__main__':
 k,n=map(int,sys.argv[1:3]);out=[]
 for j in range(k,48,n):
  meta,x=secondary(j)
  if meta['retained']>=16:
   I=sets(12)//4;d=(I[:,0]!=I[:,1]).astype(float)
   out+=trial(meta['task'],x,d/d.sum(),'newbin'if meta['binary']else 'newsoft',j)
   print(meta['task'],len(out),flush=True)
 putrows('restart'+str(k),out)
