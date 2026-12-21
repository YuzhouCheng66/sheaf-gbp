from birchdev import *
import aspenfactor as af
from scipy.optimize import linear_sum_assignment
third=['01-ai_Yi-1.5-34B-Chat','01-ai_Yi-1.5-6B-Chat','01-ai_Yi-1.5-9B-Chat','01-ai_Yi-34B-Chat','gpt-35-turbo-instruct_0914','gpt-4_turbo-2024-04-09','gpt-4o-mini_2024-07-18','gpt-5-nano-2025-08-07','microsoft_Phi-3.5-MoE-instruct','microsoft_Phi-3.5-mini-instruct','microsoft_Phi-4-mini-instruct','Mixtral-8x7B-Instruct-v0.1']
@lru_cache(None)
def parallel():
 a=ct.CDLL(os.environ['ASSIGN_SO'])
 a.runassign.argtypes=[V,ct.c_int,Y,V,ct.c_int,ct.c_int,V,Y];a.runassign.restype=ct.c_double
 a.assigncheck.argtypes=[V,Y,V];a.assigncheck.restype=ct.c_double
 return a
def audit(I,A):
 g=np.random.default_rng(74052);out=[];B=parallel();L=native()
 i,j=I.T
 for k in range(96):
  w=[g.random(48),g.integers(0,3,48).astype(float),g.choice([0.,1.,1.e5],48)][k%3]
  C=np.full((12,12),np.inf);C[i,j]=C[j,i]=-w
  u,v=linear_sum_assignment(C);want=-C[u,v].mean()
  prob=np.empty(48);got=B.assigncheck(w,I,prob)
  assert abs(want-got)<1e-9 and abs(prob@A-1/6).max()<1.e-10 and prob.min()>=0
  q=g.dirichlet(np.full(8,.25))@factor(g)[:,(sets(12)[:,0]//4!=sets(12)[:,1]//4)]
  q=.99*q+.01/48;Z=q[:,None]*A
  P=np.eye(48)-Z@np.linalg.solve(Z.T@Z,Z.T)
  col=np.empty(48);cols=[]
  for e in range(48):
   assert L.probe(I,q,e,col)==1
   cols.append(col.copy())
  E=np.array(cols).T
  dif=abs(E-P).max();err=abs(E@Z).max()
  assert dif<1.e-6 and err<1.e-10
  out.append(dict(k=k,assign=abs(got-want),prob=prob.min(),low=q.min(),diff=dif,err=err))
 return out
def curve(I,A,p,X,mu,task,lab,tape):
 # Reference check at predetermined times using states already produced.
 a,b=I.T;out=[];M=np.zeros(12);z=np.zeros(12)
 for t in sorted(set([0,min(len(X)-1,7),min(len(X)-1,63),min(len(X)-1,255),len(X)-1])):
  u=p[t];Z=u[:,None]*A
  P=np.eye(48)-Z@np.linalg.lstsq(Z,np.eye(48),rcond=None)[0]
  v=u*mu;Jv=P@v;pred=.9*Jv@Jv/4
  # Independent application of the actual C++ solver to every conditional edge.
  h=native();col=np.empty(48);total=0;err=0
  for e in range(48):
   assert h.probe(I,u,e,col)==1
   total+=u[e]*.9*(mu[e]-.4)*(v@col)/4
   err=max(err,abs(col-P[:,e]).max())
  assert abs(total-pred)<1.e-9 and err<1.e-5
  out.append(dict(group=lab,task=task,draw=tape,t=t,pred=pred,actual=total,diff=err,low=u.min()))
 return out
def panel(t,X,d,lab,j,seed0,reps):
 N=len(X);I,A,avg,ref,hist,edges=materials(X,d);out=[];details=[]
 lib=native();E=parallel();B=ref['base'];K=sets(12).astype(np.int32)
 mu=((X[:,I[:,0]]-X[:,I[:,1]])**2).mean(0)
 for tape in range(reps):
  seed=seed0+1000*j+tape;g=np.random.default_rng(seed)
  x=np.ascontiguousarray(X[g.integers(0,N,N)]);U=g.random((N,3));order=g.permutation(8).astype(np.int32)
  def record(name,sec,setup=0):
   err=np.max(np.abs(hist@A-1/6));lo=hist.min()
   assert sec>=0 and np.isfinite(hist).all() and err<1e-8 and lo>=-1.e-12,(t,tape,name,sec,err,lo)
   gain=B-hist@avg
   assert gain.max()<=B-ref['face']+1.e-9
   out.append(dict(group=lab,task=t,draw=tape,N=N,method=name,**ref,gain=gain.mean(),last=gain[-1],sec=sec,setup=setup,err=err,lo=lo,**{'p%d'%k:gain[:min(k,N)].mean()for k in [8,32,128,512,2048]}))
  for name,mode,step in [('node90',3,.9),('half65',1,1.3),('raw90',0,.9),('pool90',2,.9),('third',6,1.5),('sched',7,1.),('decay',8,.9)]:
   sec=lib.stepper(x,N,I,U,mode,step,hist,edges)
   record(name,sec)
   assert hist.min()>0 and edges.min()>=0 and edges.max()<48
   if name=='node90'and tape<4:details+=curve(I,A,hist,X,mu,t,lab,tape)
  for mode,name in enumerate(('edgeucb','edgequarter','edgets','shuffledquarter')):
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
 return out,details
if __name__=='__main__':
 k,n=map(int,sys.argv[1:3]);tag=sys.argv[3];out=[];detail=[];meta=[]
 if not k:
  I=sets(12).astype(np.int32);I=I[I[:,0]//4!=I[:,1]//4];save(tag+'audit0',audit(I,incidence(I)))
 if tag in ('test','new'):
  if tag=='new':af.second=third
  for j in range(k,48,n):
   r,x=secondary(j);meta.append(r)
   if r['retained']>=16:
    I=sets(12)//4;d=(I[:,0]!=I[:,1]).astype(float)
    a,b=panel(r['task'],x,d/d.sum(),tag+('bin'if r['binary']else 'soft'),j,51000000 if tag=='test'else 91000000,64)
    out+=a;detail+=b
  save(tag+'meta'+str(k),meta)
 else:
  for g,items in enumerate([range(27)]+setsnew()):
   for j in range(k,len(items),n):
    lab,t,x,d=getpanel(g,j)
    a,b=panel(t,x,d,lab,j,93000000 if not g else 92000000+g*100000,32)
    out+=a;detail+=b
 save(tag+str(k),out);save(tag+'curve'+str(k),detail)
