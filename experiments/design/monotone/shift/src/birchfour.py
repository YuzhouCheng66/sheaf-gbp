from birchtest import *
def panel(t,X,d,lab,j,seed0,reps):
 N=len(X);I,A,avg,ref,hist,edges=materials(X,d);out=[];details=[]
 lib=native();lib.contraction.restype=ct.c_double;E=parallel();B=ref['base'];K=sets(12).astype(np.int32)
 mu=((X[:,I[:,0]]-X[:,I[:,1]])**2).mean(0)
 for tape in range(reps):
  seed=seed0+1000*j+tape;g=np.random.default_rng(seed)
  x=np.ascontiguousarray(X[g.integers(0,N,N)]);U=g.random((N,3));order=g.permutation(8).astype(np.int32)
  def record(name,sec,setup=0,z=-1):
   err=np.max(np.abs(hist@A-1/6));lo=hist.min()
   assert sec>=0 and np.isfinite(hist).all() and err<1e-8 and lo>=-1.e-12,(t,tape,name,sec,err,lo)
   gain=B-hist@avg
   assert gain.max()<=B-ref['face']+1.e-9
   bybin=np.array([w.mean()for w in np.array_split(gain,16)])
   out.append(dict(**{'bin%d'%u:v for u,v in enumerate(bybin)},z=z,group=lab,task=t,draw=tape,N=N,method=name,**ref,gain=gain.mean(),last=gain[-1],sec=sec,setup=setup,err=err,lo=lo,**{'p%d'%k:gain[:min(k,N)].mean()for k in [8,32,128,512,2048]}))
  for name,mode,step in [('node90',3,.9),('third',6,1.5),('sched',7,1.),('c8',9,8.),('ep8',10,8.),('nomix',12,8.),('mixonly',13,8.)]:
   sec=lib.stepper(x,N,I,U,mode,step,hist,edges)
   record(name,sec,z=lib.contraction())
   assert hist.min()>0 and edges.min()>=0 and edges.max()<48
  for mode,name in enumerate(('edgeucb','edgequarter','edgets')):
   sec=E.runassign(x,N,I,U,seed,mode,hist,edges)
   record(name,sec)
   assert (hist[np.arange(N),edges]>0).all()
  arm=np.empty(N,np.int32);y=np.empty(N)
  f=np.random.default_rng(seed+30000000);start=perf_counter();Q=factor(f);dt=perf_counter()-start
  for mode,name in [(0,'moss'),(2,'quarter')]:
   sec=af.lib().play(x,N,12,K,len(d),Q,8,U,order,mode,1,arm,y)
   assert sec>=0 and min(arm)>=0 and max(arm)<8
   hist[:]=Q[:,d>0][arm];record(name,sec,dt)
  H=min(1024,N//4);start=perf_counter()
  w=scores2(x,d,H,U);q=assign(np.where(d>0,-w,np.inf))
  dt=perf_counter()-start;hist[:H]=1/48;hist[H:]=q[d>0];record('pilot',0.,dt)
 print(lab,t,N,len(out),flush=True)
 return out
four=["Qwen_Qwen1.5-110B-Chat","Qwen_Qwen2.5-0.5B-Instruct","Qwen_Qwen2.5-14B-Instruct","Qwen_Qwen2.5-32B-Instruct","o1-mini_2024-09-12","o1_2024-12-17","o3-mini_2025-01-31","claude-3-5-haiku-20241022","dbrx","jamba-mini","google_gemma-2-9b-it","Llama-3.3-70B-Instruct"]
if __name__=='__main__':
 k,n=map(int,sys.argv[1:3]);out=[];meta=[]
 assert set(four).isdisjoint(third+af.second)
 af.second=four
 for j in range(k,48,n):
  r,x=secondary(j);meta.append(r)
  if r['retained']>=16:
   I=sets(12)//4;d=(I[:,0]!=I[:,1]).astype(float)
   out+=panel(r['task'],x,d/d.sum(),'fourbin' if r['binary'] else 'foursoft',j,105000000,64)
 save('fourmeta'+str(k),meta)
 if out:save('four'+str(k),out)
 else:
  with (O/('birch-four'+str(k)+'.csv')).open('x')as f:f.write('group,task,draw,N,method\n')
