from lindenget import P,O,cols,save,sha
from pathlib import Path
import numpy as np,json,csv,sys,os
from time import perf_counter
import ctypes as ct
from scipy.optimize import linear_sum_assignment
from functools import lru_cache
from itertools import combinations
def sets(n):return np.array(list(combinations(range(n),2)),np.int32)
K=sets(12)
mask=K[:,0]//4!=K[:,1]//4
I=K[mask];a,b=I.T
A=np.eye(12)[a]+np.eye(12)[b]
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

def best(cost):
 c=np.full((12,12),np.inf);c[a,b]=c[b,a]=cost
 u,v=linear_sum_assignment(c)
 r=np.zeros_like(c);r[u,v]=1/12
 return r[a,b]+r[b,a]
@lru_cache(None)
def lib():
 z=ct.CDLL(os.environ['LINDEN_SO'])
 i=ct.c_int;f=ct.c_double
 V=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
 Y=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
 z.matpol.argtypes=[V,f,V,i,i,Y,i,V,i,V,Y,i,i,Y,V]
 z.index_policy.argtypes=[V,f,V,i,Y,V,i,i,V,Y]
 z.learner.argtypes=[V,f,V,i,Y,V,i,V,Y,V]
 z.matpol.restype=z.index_policy.restype=z.learner.restype=f
 return z
def group(tag,k=0,n=1):
 if tag=='tab':
  for r in csv.DictReader(open(O/'linden-get0.csv')):
   if r['status']!='available':continue
   t=r['task'];j=int(r['j'])
   if j%n!=k:continue
   m=(P/(t+'-metadata.json')).read_bytes()
   u=(P/(t+'-pred-test.dat')).read_bytes()
   assert sha(m)==r['meta']and sha(u)==r['test'];m=json.loads(m)
   X=np.frombuffer(u,dtype=m['dtype']).reshape(m['pred_test_shape'])[[m['models'].index(c) for c in cols]].T.astype(float)
   clean=X[((X>=0)&(X<=1)).all(1)]
   yield j,t,X.shape[0],clean,None,';'.join(cols)
 if tag=='prompt':
  import prisminputs as pr
  M=list(csv.DictReader(open('shift/prompt-files.csv')))
  D={}
  for v in M:D.setdefault(v['name'].split('/')[0],[]).append(v)
  assert len(D)==57
  for j,t in enumerate(sorted(D)):
   if j%n!=k:continue
   g=np.random.default_rng(920461+j);g.permutation(15);slot=g.permutation(100)[32]
   panel=sorted(D[t],key=lambda z:z['name'])[:12];X=[]
   for r in panel:
    pr.source(r,False)
    tab=pr.pq.read_table(pr.DEST/r['name'],use_threads=False)
    assert tab.num_rows==100 and tab.column_names==['example_%s'%i for i in range(tab.num_columns)]
    X.append([col[slot].as_py()for col in tab.columns])
   x=np.array(X,float).T;assert np.isin(x,[0.,1.]).all()
   yield j,t,len(x),x,None,str(slot)+';'+';'.join(v['name']for v in panel)
 if tag=='route':
  import pgxdata as pg
  for line in (O/'pg-xdata.sha256').read_text().splitlines():
   h,p=line.split()
   if p.endswith(('llm_candidates/train.parquet','llmrouter_generic/test.parquet','llmrouter_generic_queries/test.parquet')):assert sha(Path(p).read_bytes())==h
  f,y,c,_=pg.extract('gx','test',pg.prices(),{},set())
  assert len(y)==2100 and len(set(f['task']))==6
  for j,t in enumerate(sorted(set(f['task']))):
   ix=f['task']==t
   x=(f['x'][ix,:12]==y[ix,None]).astype(float)
   Y=[c[key][ix,:12]for key in ('sec','tok','usd')]
   assert all(np.isfinite(z).all()and z.min()>=0 for z in Y)
   yield j,t,len(x),x,Y,';'.join(f['names'][:12])
def trial(tag,j,t,X,C,rep,lam):
 z=lib();T=len(X);R=[]
 times,tok,usd=C if C else (np.zeros_like(X),)*3
 S=np.minimum(1,times/10)
 err=(((X[:,a]+X[:,b])/2-X.mean(1)[:,None])**2).mean(0)
 lag=np.maximum(S[:,a],S[:,b]).mean(0)
 mx=np.maximum(times[:,a],times[:,b]).mean(0)
 cash=(usd[:,a]+usd[:,b]).mean(0);tokens=(tok[:,a]+tok[:,b]).mean(0)
 reward=((X[:,a]-X[:,b])**2+2*lam*(1-abs(S[:,a]-S[:,b]))).mean(0)/(1+2*lam)
 loss=err+lam*lag;B=loss.mean();oracle=B-best(loss)@loss
 assert abs(B-best(-reward)@loss-oracle)<1.e-9
 seed0={'tab':122,'vote':122,'route':124,'prompt':123}[tag]*1000000
 hist=np.empty((T,48));idx=np.empty(T,np.int32);y=np.empty(T);logs=np.empty((T,2))
 for draw in range(rep):
  seed=seed0+1000*j+draw;g=np.random.default_rng(seed)
  ix=g.integers(0,T,T);x=np.ascontiguousarray(X[ix]);s=np.ascontiguousarray(S[ix])
  U=g.random((T,3));order=g.permutation(8).astype(np.int32)
  def record(name,sec,setup=0,proj=False):
   q=hist.mean(0);e=float(abs(hist@A-1/6).max());lo=hist.min()
   assert sec>=0 and hist.shape==(T,48)and e<1.e-8 and lo>=0 and (not proj or lo>0),(tag,t,name,sec,e,lo)
   gain=B-hist@loss
   assert np.isfinite(gain).all() and gain.max()<=oracle+1.e-8
   assert abs(gain.mean()-(q@reward-reward.mean())*(1+2*lam)/4)<1e-9
   assert abs(q@cash-cash.mean())<1.e-9 and abs(q@tokens-tokens.mean())<1.e-5
   R.append(dict(group=tag,task=t,j=j,T=T,draw=draw,lam=lam,method=name,sec=sec,setup=setup,base=B,oracle=oracle,gain=gain.mean(),mse=err@q,mse0=err.mean(),wait=lag@q,wait0=lag.mean(),maxsec=mx@q,maxsec0=mx.mean(),bill=q@cash,usd0=cash.mean(),tokens=q@tokens,tokens0=tokens.mean(),err=e,lo=lo,alpha=logs[:,0].mean()if proj else 0,zmax=logs[:,1].max()if proj else 0,**{'p%d'%k:gain[:k].mean()for k in [8,32,128,512,2048]},final=gain[-1]))
  for mode,name in enumerate(['c8','third','node90','rank','sham','step','edgeboost']):
   sec=z.learner(s,lam,x,T,I,U,mode,hist,idx,logs)
   assert logs[:,1].max()<1 and (idx>=0).all() and (idx<48).all()
   record(name,sec,proj=True)
  for mode,name in enumerate(['ucb','edgequarter','edgets','shuffle','pred','warm']):
   if mode==3:continue
   sec=z.index_policy(s,lam,x,T,I,U,seed,mode,hist,idx)
   record(name,sec)
  start=perf_counter();Q=factor(np.random.default_rng(seed+30000000));dt=perf_counter()-start
  for mode,name in [(0,'moss'),(2,'quarter'),(5,'rawmatch')]:
   sec=z.matpol(s,lam,x,T,12,K,len(K),Q,8,U,order,mode,1,idx,y)
   hist[:]=Q[:,mask][idx];record(name,sec,dt)
  start=perf_counter();H=min(1024,T//4)
  w=np.floor(U[:H,0]*48).astype(int);i,l=I[w].T;u=np.arange(H)
  rew=((x[u,i]-x[u,l])**2+2*lam*(1-abs(s[u,i]-s[u,l])))/(1+2*lam)
  fit=(np.bincount(w,weights=rew,minlength=48)+8*rew.mean())/(np.bincount(w,minlength=48)+8)
  q=best(-fit);dt=perf_counter()-start;hist[:H]=1/48;hist[H:]=q;record('pilot',0.,dt)
  if tag=='route':
   start=perf_counter();obs=np.r_[s[u,i],s[u,l]];v=np.r_[i,l]
   est=(np.bincount(v,weights=obs,minlength=12)+2*obs.mean())/(np.bincount(v,minlength=12)+2)
   q=best(abs(est[a]-est[b]));dt=perf_counter()-start;hist[H:]=q;record('lagpilot',0.,dt)
 print(tag,j,t,T,lam,len(R),flush=True)
 return R
if __name__=='__main__':
 tag=sys.argv[1];k,n=map(int,sys.argv[2:]);out=[];meta=[]
 for j,t,N,X,C,desc in group(tag,k,n):
  if j%n!=k:continue
  ok=tag!='tab'or len(X)>=100
  meta.append(dict(group=tag,j=j,task=t,N=N,retained=len(X),included=int(ok),sha=sha(np.ascontiguousarray(X).tobytes()),fields=desc))
  if not ok:continue
  for lam in ([0.,.25,1.] if tag=='route'else [0.]):
   out+=trial(tag,j,t,X,C,64,lam)
  if tag=='tab':out+=trial('vote',j,t,(X>=.5).astype(float),C,64,0.)
 save(tag+str(k),out);save(tag+'meta'+str(k),meta)
