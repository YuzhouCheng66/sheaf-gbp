from aspenfactor import *
def trial(t,X,d,lab,j):
 N=len(X);I=sets(12).astype(np.int32);i,h=I.T;E=np.flatnonzero(d);H=min(1024,N//4)
 R,ref=reference(X,d);avg=R.mean(0);base=ref['base'];a,b=I[E].T
 row=np.arange(12);rev=np.full((12,12),-1,np.int32);rev[a,b]=rev[b,a]=E
 arm=np.empty(N,np.int32);y=np.empty(N);out=[]
 for tape in range(64):
  seed=51000000+1000*j+tape;g=np.random.default_rng(seed)
  ix=g.integers(0,N,N);u=g.random((N,3));order=g.permutation(8).astype(np.int32)
  x=np.ascontiguousarray(X[ix]);coin=u[:,1];col=np.floor(12*u[:,0]).astype(int)
  def add(method,gain,sec):
   assert np.isfinite(gain).all()and gain.shape==(N,)
   assert max(gain)<=base-ref['face']+1.e-10
   out.append(dict(group=lab,task=t,draw=tape,stream='iid',N=N,plan='full',method=method,**ref,
    gain=gain.mean(),sec=sec,**{'p%d'%k:gain[:min(k,N)].mean()for k in [8,9,16,32,64,128,256,512,1024]}))
  for plan in ['match','perm','repeat']:
   f=np.random.default_rng(seed+30000000)
   Q=layers(f.random(len(d)),d)if plan=='perm'else factor(f)
   if plan=='repeat':Q=twins(Q[0],d,8)
   sec=lib().play(x,N,12,I,len(d),Q,8,u,order,0,1,arm,y)
   assert sec>=0;v=base-Q@avg;add(plan,v[arm],sec)
   if plan=='match':add('oracle_arm',np.full(N,max(v)),0.)
  add('oracle_face',np.full(N,base-ref['face']),0.)
  start=perf_counter()
  mu=scores2(x,d,H,u);q=assign(np.where(d>0,-mu,np.inf))
  sec=perf_counter()-start;gain=np.full(N,base-q@avg);gain[:H]=0
  add('pilot',gain,sec)
  for method in ['edgeucb','edgequarter','edgets']:
   start=perf_counter()
   rng=np.random.default_rng(seed+84000000)
   C=np.full((12,12),np.inf);counts=np.zeros(len(d));total=np.zeros(len(d));gain=np.empty(N)
   bonus=1 if method=='edgeucb'else .25
   for s in range(N):
    if method=='edgets':
     index=rng.beta(total[E]+1,counts[E]-total[E]+1)
    else:
     ct=counts[E];den=np.maximum(ct,1)
     index=np.where(ct>0,total[E]/den+bonus*np.sqrt(2*np.log(s+1)/den),1.e5)
    C[a,b]=C[b,a]=-index
    z=linear_sum_assignment(C)[1]
    edges=rev[row,z];e=edges[col[s]]
    assert e>=0
    gain[s]=base-avg[edges].sum()/12
    reward=(x[s,i[e]]-x[s,h[e]])**2
    counts[e]+=1;total[e]+=(reward>coin[s]) if method=='edgets'else reward
   add(method,gain,perf_counter()-start)
 return out
if __name__=='__main__':
 k,n=map(int,sys.argv[1:3]);out=[]
 for j in range(k,48,n):
  meta,x=secondary(j)
  if meta['retained']>=16:
   I=sets(12)//4;d=(I[:,0]!=I[:,1]).astype(float)
   out+=trial(meta['task'],x,d/d.sum(),'newbin'if meta['binary']else 'newsoft',j)
   print(meta['task'],len(out),flush=True)
 putrows('edge'+str(k),out)
