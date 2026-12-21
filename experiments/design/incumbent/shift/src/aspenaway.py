from aspenrun import *
def bank(j):
 t,x,d=restorew(j);I=sets(12);plans={m:[]for m in ['raw','cap2','cap3','peel','random']}
 for tape in range(16):
  gen=np.random.default_rng(9100000+j*1000+tape)
  ix=gen.permutation(len(x))[:1024];U=gen.random((len(ix),1))
  mu=scores2(x[ix],d,len(ix),U)
  for name,L in plans.items():
   q=make(mu,d,name)if name!='random'else layers(gen.random(len(mu)),d)
   assert np.max(abs(q.mean(0)-d))<1e-9 and np.max(abs(q@incidence(I)-1/6))<1e-9
   if name=='raw'and len(q)<8:q=twins(q[0],d,8)
   L.append(q)
 np.savez(Path(os.environ['TMPDIR'])/('arms%d.npz'%j),**plans)
def replay(j):
 t,X,d=restorew(j);N=len(X);I=sets(12).astype(np.int32);y=np.empty(N);arm=np.empty(N,np.int32)
 R,ref=reference(X,d);out=[];F=np.empty((N,5))
 E=np.empty((N,2));rates,C=schedule(N)
 B=[dict(np.load(Path(os.environ['TMPDIR'])/('arms%d.npz'%k)))for k in range(27)]
 for law in ['shuffle','iid']:
  for tape in range(16):
   gen=np.random.default_rng(9200000+j*1000+tape)
   ix=gen.permutation(N)if law=='shuffle'else gen.integers(0,N,N)
   x=np.ascontiguousarray(X[ix]);u=gen.uniform(size=(N,3));order=gen.permutation(8)
   cost=R[ix]if law=='shuffle'else np.broadcast_to(R.mean(0),(N,len(d)));base=np.ascontiguousarray(cost@d)
   for k in range(27):
    if j==k:continue
    for name,plans in B[k].items():
     Q=plans[tape];K=len(Q);q=Q[0];prior=np.ascontiguousarray(order[order<K],dtype=np.int32)
     diff=base[:,None]-cost@Q.T
     common=dict(task=t,source=WT[k],draw=tape,stream=law,N=N,plan=name,K=K,base=ref['base'],pure=diff[:,0].mean(),best=diff.mean(0).max())
     def add(policy,v,sec):out.append(dict(**common,method=policy,gain=v,sec=sec))
     for mode in ([0,2,1]if K==2 else [0,2]):
      sec=lib().play(x,N,12,I,len(d),Q,K,u,prior,mode,0,arm,y)
      assert sec>=0
      add(['moss','symmetric_ucb','quarter'][mode],diff[np.arange(N),arm].mean(),sec)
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
  for j in range(i,27,n):bank(j)
 else:putrows('away'+str(i),[r for j in range(i,27,n)for r in replay(j)])
