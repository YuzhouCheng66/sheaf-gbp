"""Follow-up sample replication. New seeds. Omitted mode and perturbed bases."""
from crownlabel import *
from functools import lru_cache
@lru_cache(None)
def prepare(e,b):
 p,Q,g,U,d,feat,dx,dic,info=init(e,b)
 prior=p@Q[0];mu=prior@Y
 q=(prior[:,None]*(Y-mu))@np.linalg.inv(((Y-mu).T*prior)@(Y-mu))
 L=np.c_[np.ones(64),Z]
 proj=lambda A,F:F@np.linalg.solve((F.T*p)@F,(F.T*p)@A)
 F=feat['exact2']
 B=np.c_[L,T,F];v=Z.prod(1);v-=proj(v,B)
 v/=np.sqrt(p@(v*v))
 cases=list(Q);factors=[1.]*5+[info['rotate']]
 for h in [30,60,'exchange','six']:
  if h=='six':W=np.outer(v,[np.linalg.norm(d),0.])
  else:
   if h=='exchange':V=np.array([[0.,1.],[1.,0.]])
   else:
    a=np.deg2rad(h);V=np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]])
   W=(F*d)@V@U
  D=W@q.T
  w=min(1.,.95/np.max(-D/Q[4]));cases.append(Q[4]+w*D);factors.append(w)
 H=np.stack(cases)
 assert H.min()>0 and np.max(abs(H.sum(-1)-1))<1.e-10
 assert np.max(abs(p@H-prior))<1.e-10 and np.max(abs((Z.T*p)@(H@Y-g)))<1.e-10
 def noise(sig,rng):
  beta=e*np.clip(np.array([.60,.72,.84,.67,.77,.87])+sig*rng.normal(size=6),.1,.98)
  D=prior*np.prod((1+Z[:,None,:]*beta*Y.repeat(3,axis=1)[None,:,:])/2,2)
  w=D.sum(1);f=D@Y/w[:,None]
  hd=lambda F:F@np.linalg.solve((F.T*w)@F,(F.T*w)@f)
  t=hd(np.c_[L,T])-hd(L);t-=proj(t,L)
  return t@power(t,p)
 return p,H,g,U,d,feat,dx,dic,factors,noise

def trial2(e,b,c,n,r):
 p,Q,g,U,d,feat,dx,dic,factors,noise=prepare(e,b);q=Q[c];goal=q@Y
 group=['same','flip','flip','same','same','turn','other','other','other','off'][c]
 rng=np.random.default_rng([190453933,int(100*e),b,c,n,r])
 W=rng.multinomial(n//4,(p[:,None]*q).ravel(),size=4).reshape(4,64,4)
 N=W.sum(2);R=W@Y-N[:,:,None]*g;D=R.sum(0)/n
 ans=[];t=clock()
 def add(k,C,loss=''):
  nonlocal t
  us=(clock()-t)/1.e3
  test=lambda x: p@np.square(x-goal).sum(1)/8
  ans.append(dict(e=e,b=b,case=c,group=group,scale=factors[c],n=n,rep=r,method=k,excess=test((g+C).clip(-1,1)),raw=test(g+C),floor=loss,us=us))
  t=clock()
 F=feat['exact2'];X=feat['cubic2'];h=(F*d)@U
 add('affine',np.zeros_like(h));add('reference',h)
 add('scalar',np.clip((D*h).sum()/(d@d),-1,1)*h)
 for k,f,y in [('exact',F,np.ones(2)),('cubic',X,dx)]:
  w=((D@U.T)*f).sum(0)/y
  add(k,(f*np.clip(w,-d,d))@U)
 for k,G in dic.items():add(k,fit(R,N,G))
 for tag,J in [('full',dic['mapCubic']),('fullExact',F),('small',noise(.05,rng)),('large',noise(.15,rng))]:
  E=J.T@D;M=J@((J.T*p)@(goal-g));floor=p@np.square(M+g-goal).sum(1)/8
  add(tag,J@E,floor)
  if tag=='full':
   # Right singular modes of the exact predictor projected onto degree <=3.
   # Orthogonalize their columns relative to the reference report law.
   norm=np.minimum(1.,d/np.maximum(1.e-30,np.linalg.norm(E,axis=1)))
   add('capped',J@(norm[:,None]*E),floor)
 return ans
def totals(z):
 from collections import defaultdict
 d=defaultdict(list)
 for v in z:d[(v['group'],v['method'],v['n'])].append([v['raw'],v['excess'],v['floor']if v['floor']!=''else np.nan,v['us']])
 for (g,k,n),a in sorted(d.items()):
  u,v,w,x=np.array(a).T
  yield dict(group=g,method=k,n=n,rows=len(a),raw=u.mean(),excess=v.mean(),floor=w.mean()if np.isfinite(w[0])else '',us=np.median(x))
if __name__=='__main__':
 try:
  jobs=itertools.product([.35,.65,.9],range(2),range(10),[256,4096,65536],range(48))
  data=[z for i,h in enumerate(jobs)if i%comm.size==comm.rank for z in trial2(*h)]
  gathered=comm.gather(data,root=0)
  if comm.rank==0:
   v=sum(gathered,[]);save('turnsum',list(totals(v)));save('turn',v)
 except BaseException:traceback.print_exc();comm.Abort(1)
