from birchtest import *
def panel(t,X,d,lab,j,seed0,reps):
 N=len(X);I,A,avg,ref,hist,edges=materials(X,d);out=[];details=[]
 lib=native();B=ref['base'];K=sets(12).astype(np.int32)
 mu=((X[:,I[:,0]]-X[:,I[:,1]])**2).mean(0)
 for tape in range(reps):
  seed=seed0+1000*j+tape;g=np.random.default_rng(seed)
  x=np.ascontiguousarray(X[g.integers(0,N,N)]);U=g.random((N,3));order=g.permutation(8).astype(np.int32)
  def record(name,sec,setup=0):
   err=np.max(np.abs(hist@A-1/6));lo=hist.min()
   assert sec>=0 and np.isfinite(hist).all() and err<1e-8 and lo>=-1.e-12,(t,tape,name,sec,err,lo)
   gain=B-hist@avg
   assert gain.max()<=B-ref['face']+1.e-9
   bybin=np.array([w.mean()for w in np.array_split(gain,16)])
   out.append(dict(**{'bin%d'%u:v for u,v in enumerate(bybin)},group=lab,task=t,draw=tape,N=N,method=name,**ref,gain=gain.mean(),last=gain[-1],sec=sec,setup=setup,err=err,lo=lo,**{'p%d'%k:gain[:min(k,N)].mean()for k in [8,32,128,512,2048]}))
  for name,mode,step in [('node90',3,.9),('third',6,1.5),('sched',7,1.),('c2',9,2.),('c8',9,8.),('c16',9,16.),('ep8',10,8.),('coin8',11,8.)]:
   sec=lib.stepper(x,N,I,U,mode,step,hist,edges)
   record(name,sec)
   assert hist.min()>0 and edges.min()>=0 and edges.max()<48
  arm=np.empty(N,np.int32);y=np.empty(N)
  f=np.random.default_rng(seed+30000000);start=perf_counter();Q=factor(f);dt=perf_counter()-start
  sec=af.lib().play(x,N,12,K,len(d),Q,8,U,order,2,1,arm,y)
  assert sec>=0 and min(arm)>=0 and max(arm)<8
  hist[:]=Q[:,d>0][arm];record('quarter',sec,dt)
 print(lab,t,N,len(out),flush=True)
 return out
if __name__=='__main__':
 k,n=map(int,sys.argv[1:3]);out=[]
 for tag in ['test','new']:
  if tag=='new':af.second=third
  for j in range(k,48,n):
   r,x=secondary(j)
   if r['retained']>=16:
    I=sets(12)//4;d=(I[:,0]!=I[:,1]).astype(float)
    out+=panel(r['task'],x,d/d.sum(),tag+('bin'if r['binary']else 'soft'),j,51000000 if tag=='test'else 91000000,64)
 save('rate'+str(k),out)
