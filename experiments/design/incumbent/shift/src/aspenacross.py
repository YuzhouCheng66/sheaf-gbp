from aspenrun import *
NAMES=[r['task']for r in setsnew()[0]]
@lru_cache(None)
def thompson():
 fun=ct.CDLL(os.environ['TS_SO']).ts
 Y=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
 V=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
 fun.argtypes=[V,ct.c_int,Y,ct.c_int,V,V,ct.c_int,Y]
 fun.restype=ct.c_double
 return fun
def dual(mu,d):
 ok=d>0;X=incidence(sets(12)[ok]);m=X.shape[0]
 A=np.block([[X,-np.eye(m)],[-X,-np.eye(m)]])
 res=linprog(np.r_[np.zeros(12),d[ok]],A_ub=A,b_ub=np.r_[mu[ok],-mu[ok]],bounds=[(None,None)]*12+[(0,None)]*m,method='highs-ds',options={'threads':1})
 assert res.success
 return res.fun
def bank(j):
 t,x,d=getpanel(1,j)[1:];I=sets(12);cert=[];plans={m:[]for m in ['raw','cap2','cap3','peel','random','gauss']}
 for tape in range(64):
  gen=np.random.default_rng(32000000+j*1000+tape)
  ix=gen.permutation(len(x))[:1024];U=gen.random((len(ix),1))
  mu=scores2(x[ix],d,len(ix),U)
  for name,L in plans.items():
   if name=='gauss':
    ok=d>0;A=incidence(I[ok]).T;W=A*d[ok];L0=W@A.T
    z=d[ok]*(mu[ok]-A.T@np.linalg.solve(L0,W@mu[ok]));a=max(abs(z/d[ok]))
    h=d*0
    if a>1e-12:h[ok]=z/a
    q=np.stack([d+h,d-h]);q=np.maximum(q,0.)
   else:q=make(mu,d,name)if name!='random'else layers(gen.random(len(mu)),d)
   if name=='cap2':
    primal=(q[0]-d)@mu;dualval=dual(mu,d)
    assert abs(primal-dualval)<1e-8
    cert.append(dict(task=t,draw=tape,primal=primal,dual=dualval))
   assert np.max(abs(q.mean(0)-d))<1e-9 and np.max(abs(q@incidence(I)-1/6))<1e-9
   if name=='raw'and len(q)<8:q=twins(q[0],d,8)
   L.append(q)
 putrows("dual"+str(j),cert)
 np.savez(Path(os.environ['TMPDIR'])/('external%d.npz'%j),**plans)
def replay(j):
 t,X,d=getpanel(1,j)[1:];N=len(X);I=sets(12).astype(np.int32);y=np.empty(N);arm=np.empty(N,np.int32)
 R,ref=reference(X,d);out=[];F=np.empty((N,5))
 E=np.empty((N,2));rates,C=schedule(N)
 B=[dict(np.load(Path(os.environ['TMPDIR'])/('external%d.npz'%k)))for k in range(9)]
 for law in ['shuffle','iid']:
  for tape in range(64):
   gen=np.random.default_rng(38000000+j*1000+tape)
   ix=gen.permutation(N)if law=='shuffle'else gen.integers(0,N,N)
   x=np.ascontiguousarray(X[ix]);u=gen.uniform(size=(N,3));order=gen.permutation(8)
   cost=R[ix]if law=='shuffle'else np.broadcast_to(R.mean(0),(N,len(d)));base=np.ascontiguousarray(cost@d)
   for k in range(9):
    if j==k:continue
    for name,plans in B[k].items():
     Q=plans[tape];K=len(Q);q=Q[0];prior=np.ascontiguousarray(order[order<K],dtype=np.int32)
     diff=base[:,None]-cost@Q.T
     common=dict(task=t,source=NAMES[k],draw=tape,stream=law,N=N,plan=name,K=K,base=ref['base'],pure=diff[:,0].mean(),best=diff.mean(0).max())
     def add(policy,v,sec):out.append(dict(**common,method=policy,gain=v,sec=sec))
     for mode in ([0,2,1]if K==2 else [0,2]):
      sec=lib().play(x,N,12,I,len(d),Q,K,u,prior,mode,0,arm,y)
      assert sec>=0
      add(['moss','symmetric_ucb','quarter'][mode],diff[np.arange(N),arm].mean(),sec)
     if name in ('raw','cap2'):
      for alt in (['ts','sym_ts']if K==2 else ['ts']):
       A=Q if alt=='sym_ts'else np.stack([q,d]);Z=diff if alt=='sym_ts'else np.c_[diff[:,0],np.zeros(N)]
       sec=thompson()(x,N,I,len(d),A,u,430000+j*10000+100*k+tape,arm)
       add(alt,Z[np.arange(N),arm].mean(),sec)
     if name in ('raw','cap2','cap3'):
      a=1/K;b=Q[1];c=min(.5,np.sqrt((K-1)/N))
      sec=call()(x,N,12,I,len(d),q,b,u,a,0,c,0.,F)
      assert sec>=0
      add('reciprocal',(F[:,0]-a)@diff[:,0]/(N*(1-a)),sec)
      sec=lib().bell(x,N,12,I,len(d),Q,u,rates,a,E,y,1);assert sec>=0
      add('bell',(E[:,0]-a)@diff[:,0]/(N*(1-a)),sec)
      res=np.empty(12)
      assert tests()(x,N,I,len(d),d,q,u,base,np.ascontiguousarray(cost@q),res)>0
      for h,tag in enumerate(['ucb','cons05','cons20','gate']):add(tag,res[3*h]/N,res[3*h+2])
 print(j,'done',flush=True)
 return out
if __name__=='__main__':
 i,n=map(int,sys.argv[1:3])
 if sys.argv[3]=='fit':
  for j in range(i,9,n):bank(j)
 else:putrows('across'+str(i),[r for j in range(i,9,n)for r in replay(j)])
