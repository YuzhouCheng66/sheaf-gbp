from aspenrun import *
@lru_cache(None)
def beta_ts():
 a=ct.CDLL(os.environ['F_SO']).beta_draw
 Y=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
 V=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
 a.argtypes=[V,ct.c_int,Y,ct.c_int,V,ct.c_int,V,ct.c_int,Y]
 a.restype=ct.c_double
 return a
def factor(g):
 # 1-factorization of K_{4,4,4} lifted from K_{2,2,2}
 z=np.array([g.permutation(4)+4*k for k in range(3)])
 idx=np.zeros((12,12),int);I=sets(12);idx[I[:,0],I[:,1]]=idx[I[:,1],I[:,0]]=np.arange(len(I))
 Q=np.zeros((8,len(I)))
 for i in (0,1):
  for j in (0,1):
   for s in (0,1):
    a=4*i+2*j+s
    for l in (0,1):
     y=l^s
     for u,v in [(z[0,2*i+l],z[1,2*j+y]),(z[0,2*(1-i)+l],z[2,2*(i^j)+y]),(z[1,2*(1-j)+l],z[2,2*(1-(i^j))+y])]:
      Q[a,idx[u,v]]=1/6
 return Q
def batch(t,X,d,lab,j,reps,seed0):
 N=len(X);I=sets(12).astype(np.int32)
 R,ref=reference(X,d);avg=R.mean(0);base=ref['base'];r=((X[:,I[:,0]]-X[:,I[:,1]])**2).mean(0)
 ok=d>0;W=incidence(I[ok]);p=d[ok];theta=np.linalg.lstsq(W,r[ok],rcond=None)[0]
 xi=r[ok]-W@theta;V=p@(xi*xi)
 out=[];arm=np.empty(N,np.int32);y=np.empty(N)
 for law in ['iid','shuffle']:
  for tape in range(reps):
   seed=seed0+1000*j+tape
   g=np.random.default_rng(seed);ix=g.integers(0,N,N)if law=='iid'else g.permutation(N)
   u=g.random((N,3));order=g.permutation(8).astype(np.int32)
   x=np.ascontiguousarray(X[ix]);cost=np.broadcast_to(avg,(N,len(d)))if law=='iid'else R[ix]
   for plan in ['match','perm','repeat']:
    # Equal input to the first-arm control, no offline teacher reports
    f=np.random.default_rng(seed+30000000)
    tm=perf_counter();Q=layers(f.random(len(d)),d)if plan=='perm'else factor(f)
    if plan=='repeat':Q=twins(Q[0],d,8)
    setup=perf_counter()-tm
    err=max(abs(Q@incidence(I)-1/6).max(),abs(Q.mean(0)-d).max(),-Q.min())
    assert err<1.e-10
    G=Q[:,ok];c=G@r[ok];var=c.var();within=(G@(xi*xi)-(G@xi)**2).mean()
    assert abs(var+within-V)<1.e-10
    gap=(cost@d)[:,None]-cost@Q.T
    baseline=dict(group=lab,task=t,stream=law,draw=tape,N=N,plan=plan,**ref,setup=setup,err=err,energy=(Q*Q).sum()/8-d@d,V=V,var=var,within=within,first=gap[:,0].mean(),opt=gap.mean(0).max())
    for mode,method in [(0,'moss'),(1,'ucb'),(2,'quarter'),(3,'greedy'),(4,'commit'),(8,'ts')]:
     if mode==8:sec=beta_ts()(x,N,I,len(d),Q,8,u,seed,arm)
     else:sec=lib().play(x,N,12,I,len(d),Q,8,u,order,mode,max(1,N//40),arm,y)
     assert sec>=0 and arm.min()>=0 and arm.max()<8
     wins=gap[np.arange(N),arm]
     out.append(dict(**baseline,method=method,gain=wins.mean(),early=wins[:min(N,100)].mean(),sec=sec))
 print(lab,t,N,'done',flush=True)
 return out
second=['allenai_OLMo-2-0325-32B-Instruct','allenai_OLMo-2-1124-13B-Instruct','allenai_OLMo-2-1124-7B-Instruct','allenai_OLMoE-1B-7B-0125-Instruct']+['tiiuae_Falcon3-'+str(x)+'B-Instruct'for x in [1,3,7,10]]+['meta-llama_Llama-2-70b-chat-hf','meta-llama_Llama-2-7b-chat-hf','meta-llama_Llama-3.2-1B-Instruct','meta-llama_Llama-3.2-3B-Instruct']
def secondary(j):
 row=list(csv.DictReader(open(O/'aspen-get0.csv')))[j];t=row['task'];p=src.dest/(t+'.parquet')
 assert src.digest(p)==row['sha']
 if not set(second+['item_key'])<=set(src.pq.read_schema(p).names):return dict(task=t,N=row['N'],available=0,dup=-1,retained=0,binary=-1),None
 old=src.models;src.models=second
 try:N,dup,x=src.read(p)
 finally:src.models=old
 return dict(task=t,N=N,available=1,dup=dup,retained=len(x),binary=int(np.isin(x,[0.,1.]).all())),x
if __name__=='__main__':
 i,n=map(int,sys.argv[1:3]);out=[];records=[]
 for j in range(i,48,n):
  meta,x=secondary(j);records.append(meta)
  if meta['retained']>=16:
   I=sets(12)//4;d=(I[:,0]!=I[:,1]).astype(float)
   out+=batch(meta['task'],x,d/d.sum(),'newbin'if meta['binary']else 'newsoft',j,64,51000000)
 for g,H in enumerate([range(27)]+setsnew()):
  for j in range(i,len(H),n):
   lab,t,X,d=getpanel(g,j);out+=batch(t,X,d,lab,j,32,61000000+g*1000000)
 putrows('factor'+str(i),out);putrows('retain'+str(i),records)
