from aspenfactor import *
V=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
Y=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
@lru_cache(None)
def native():
 a=ct.CDLL(os.environ['BIRCH_SO'])
 a.stepper.argtypes=[V,ct.c_int,Y,V,ct.c_int,ct.c_double,V,Y];a.stepper.restype=ct.c_double
 a.probe.argtypes=[Y,V,ct.c_int,V];a.probe.restype=ct.c_int
 return a
def save(tag,rows):
 with (O/('birch-'+tag+'.csv')).open('x')as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def materials(X,d):
 N=len(X);I=np.ascontiguousarray(sets(12)[d>0],dtype=np.int32);A=incidence(I)
 R,ref=reference(X,d);avg=R[:,d>0].mean(0);base=ref['base']
 assert abs(avg.mean()-base)<1.e-10 and len(I)==48
 return I,A,avg,ref,np.empty((N,48)),np.empty(N,np.int32)
def trial(t,X,d,j):
 N=len(X);I,A,avg,ref,hist,edges=materials(X,d);out=[]
 lib=native()
 modes=['raw','half','pool','node','jointfail','jointpass']
 for tape in range(16):
  seed=81000000+1000*j+tape;g=np.random.default_rng(seed)
  x=np.ascontiguousarray(X[g.integers(0,N,N)]);U=g.random((N,3))
  for mode,tag in enumerate(modes):
   for eta in (.05,.15,.35,.65,.9):
    step=eta/(.5 if mode==1 else 2 if mode in [4,5]else 1.)
    hist.fill(np.nan)
    sec=lib.stepper(x,N,I,U,mode,step,hist,edges)
    err=np.max(np.abs(hist@A-1/6));m=hist.min()
    valid=(sec>=0 and np.isfinite(hist).all() and err<1e-8 and m>0)
    loss=hist@avg if valid else np.full(N,np.nan)
    out.append(dict(task=t,draw=tape,N=N,method=tag,eta=eta,step=step,**ref,valid=int(valid),err=err,lo=m,sec=sec,gain=ref['base']-loss.mean(),last=ref['base']-loss[-1]))
 print(t,N,sum(r['valid'] for r in out),len(out),flush=True)
 return out
if __name__=='__main__':
 k,n=map(int,sys.argv[1:3]);out=[]
 for j in range(k,27,n):out+=trial(*restorew(j),j)
 save('dev'+str(k),out)
