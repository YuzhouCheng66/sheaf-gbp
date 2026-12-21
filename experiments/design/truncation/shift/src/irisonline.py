from iriscommon import *
def loads(name):
 lib=bind(name)
 lib.run_tree.argtypes=[ct.c_int]*3+[ct.c_void_p]*2+[ct.c_double]+[ct.c_void_p]*3
 lib.study.argtypes=[ct.c_int]*3+[ct.c_void_p]*6
 return lib
def ptr(x):
 assert x.flags['C_CONTIGUOUS']
 return ct.c_void_p(x.ctypes.data)
def tree(lib,a,nodes,width,lam,alpha):
 n=len(width);d=a.shape[1]
 y=np.zeros((n,d));m=len(lam)
 assert a.dtype==lam.dtype==float and nodes.dtype==width.dtype==np.int32
 assert lib.run_tree(m,d,n,ptr(a),ptr(lam),alpha,ptr(width),ptr(nodes),ptr(y))==0
 return y
def oracle(words,v,a):
 r=words+8
 prev=np.stack([a[r>>j] for j in [2,1,0]],axis=1)
 cur=prev.copy()
 for j in [0,1]:
  pref=r>>(2-j)
  target=(prev[:,j+1:].sum(1)-(2-j)*prev[:,j])/(3-j)
  H=np.zeros((8,v.shape[1]));np.add.at(H,pref,target)
  z=H[pref]/np.bincount(pref)[pref,None]
  cur[:,j]+=z;cur[:,j+1:]-=z[:,None,:]/(2-j)
 assert abs((cur-prev).sum(1)).max()<1e-9
 def risk(f):return ((f-v[:,None,:])**2).sum(2).mean()
 assert abs(risk(prev)-risk(cur)-((cur-prev)**2).sum(2).mean())<1e-9
 return risk(cur)
def sim(lib,a,w,v,seed,reps):
 v=np.ascontiguousarray(v);n,d=v.shape;words=w.astype(np.int32)
 lam=np.ones(3)/3;rng=np.random.default_rng(int(seed)+9823011)
 K=rng.integers(1,4,(reps,n),dtype=np.int32);O=np.zeros((reps,10,9));q=np.zeros_like(v,order='C')
 assert lib.study(d,n,reps,*(ptr(i)for i in [a,words,K,v,O,q]))==0
 nodes=(words+8)>>(3-K[0]);t=time.perf_counter()
 actual=tree(lib,a,nodes,K[0],lam,16.)
 tm=time.perf_counter()-t;diff=np.max(abs(q-actual));assert diff<1e-9
 best=oracle(words,v,a)
 d0=O[:,0,:3].mean(1)
 names=['frozen','gbp','light','mean','recent','mix','teacher','fast','ipw','complete']
 for j,name in enumerate(names):
  y=O[:,j];loss=y[:,:3].mean(1);err=np.max(abs(loss-d0-y[:,4]))/n
  if name!='teacher':assert err<1e-8 and y[:,7].max()<1e-9
  yield dict(method=name,records=n,reps=reps,oracle=best,loss=loss.mean()/n,delta=(d0-loss).mean()/n,sd=(d0-loss).std(ddof=1)/n,real=y[:,3].mean()/n,l1=y[:,0].mean()/n,l2=y[:,1].mean()/n,l3=y[:,2].mean()/n,sec=tm,replay=diff,energy=err)
def assess(desc,s,u,t,y,z,v,order):
 L,D,I,S=coder(lib,s[:,2:],y)
 words=[(tag,*[fn(a)for a in [s,u,t]])for tag,fn in [('native',lambda a:a[:,0]),('order',lambda a:order[a[:,0]]),('full',lambda a:L[index(a)])]]
 ss=[];mm=[]
 for name,train,cal,test in words:
  T=tables(train,y)
  trainloss=regress(train,y,T);valid=regress(cal,z,T);held=regress(test,v,T)
  hindsight=regress(test,v,tables(test,v))
  assert np.min(held-hindsight)>-1e-8
  ss.append(dict(**desc,code=name,train=trainloss.mean(),valid=valid.mean(),held=held.mean(),best=hindsight.mean(),drift=(held-hindsight).mean(),l1=held[0],l2=held[1],l3=held[2]))
  for r in sim(lib,dec(train,y),test,v,desc['seed'],12):
   if r['method']=='frozen':assert abs(r['loss']-held.mean())<1.e-8
   mm.append(dict(**desc,code=name,**r))
 return ss,mm
if __name__=='__main__':
 j,n=map(int,sys.argv[1:3]);lib=loads(sys.argv[3]);tag=sys.argv[4]
 ss=[];mm=[]
 for batch in feed(j,n,['added','road']):
  a,b=assess(*batch);ss+=a;mm+=b
 puti('shifted'+str(j),ss);puti('online'+str(j),mm)
