"""Exact linear crossover and independent sample tests of two nested moments."""
from crownturn import *
import sys
@lru_cache(None)
def setup(e,b):
 p,Q,g,U,d,feat,dx,dic,fac,_=prepare(e,b)
 H=dic['mapCubic'];C=dic['allCubic']
 prior=p@Q[0];mu=prior@Y
 q=(prior[:,None]*(Y-mu))@np.linalg.inv(((Y-mu).T*prior)@(Y-mu))
 v=C@((C.T*p)@T[:,0]);v-=H@((H.T*p)@v);v/=np.sqrt(p@(v*v))
 h=np.outer(v,[np.linalg.norm(d),0.]);r=(Q[7]@Y-g)/fac[7]
 assert np.max(abs((H.T*p)@h))<1.e-9
 extra=[];sc=[]
 for j in [h,(h+r)/np.sqrt(2.)]:
  D=j@q.T;w=min(1.,.95/np.max(-D/Q[4]))
  extra.append(Q[4]+w*D);sc.append(w)
 B=np.concatenate([Q,np.array(extra)])
 assert B.min()>0 and np.max(abs(B.sum(2)-1))<1.e-9 and np.max(abs((Z.T*p)@(B@Y-g)))<1.e-9
 assert np.allclose(C@((C.T*p)@H),H)
 return p,B,g,H,C,fac+sc
def preds():
 for e,b in itertools.product([.35,.65,.9],range(2)):
  p,B,g,H,C,w=setup(e,b)
  J=np.square(C).sum(1)-np.square(H).sum(1)
  for i,q in enumerate(B):
   h=q@Y-g
   v=C@((C.T*p)@h)-H@((H.T*p)@h)
   sig=p@np.square(v).sum(1)/8
   m2=(q*np.square(Y[None,:,:]-g[:,None,:]).sum(2)).sum(1)
   tax=((p*J)@m2)/8-sig
   assert tax>0
   if i<10:assert sig<1.e-23
   yield dict(e=e,b=b,case=i,w=w[i],signal=sig,variance=tax,crossing=tax/sig if i>=10 else '')
def run(x,n):
 p,Q,g,H,C,_=setup(float(x['e']),int(x['b']));case=int(x['case']);q=Q[case];target=q@Y;rep=96
 rng=np.random.default_rng([872560,int(100*float(x['e'])),int(x['b']),case,n])
 N=rng.multinomial(n//4,(p[:,None]*q).ravel(),size=(rep,4)).reshape(rep,4,64,4)
 M=N.sum(-1);R=N@Y-M[:,:,:,None]*g
 U=R.sum(1)/n;out=dict(e=x['e'],b=x['b'],case=case,n=n,pred=float(x['variance'])/n-float(x['signal']))
 vals=[];clock=time.perf_counter_ns
 for k,F in [('compact',H),('dense',C),('cv',None)]:
  t=clock()
  val=g+(F@(F.T@U)if F is not None else np.stack([fit(r,z,C)for r,z in zip(R,M)]))
  out[k+'us']=(clock()-t)/rep/1.e3
  loss=lambda V:np.square(V-target).sum(2)@p/8
  err=loss(val);out[k]=err.mean();out[k+'clip']=loss(val.clip(-1,1)).mean()
  vals.append(err)
 d=vals[1]-vals[0];out.update(gain=d.mean(),se=d.std(ddof=1)/np.sqrt(rep),wins=int(sum(d>0)))
 return out
if __name__=='__main__':
 try:
  if sys.argv[1]=='before':
   save('before',list(preds()))
  else:
   from crownfit import tab
   rows=tab('before');jobs=list(itertools.product(rows,[256,4096,65536,1048576]))
   a=comm.gather([run(*v)for v in jobs[comm.rank::comm.size]],root=0)
   if comm.rank==0:save('after',sum(a,[]))
 except BaseException:traceback.print_exc();comm.Abort(1)
