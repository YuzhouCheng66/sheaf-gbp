from branchbase import *
from loom2probe import panels
sh,n=map(int,sys.argv[1:])
def cases():
 if sh<2:yield 'robot',str(sh),'0',*robot(sh)[:4]
 for k in ['prompt','tau']:
  for unit,fold,t,u,h,v in panels(k,shard=sh,shards=n):
   yield k,unit,fold,t,h,u,v
rows=[];summ=[]
for kind,unit,fold,T,H,V,A in cases():
 m,d=T.shape[1:];p=H.shape[1];cols=list(range(p));robotic=kind=='robot'
 mu=H.mean(0);T0=T.mean(0);L=.001 if robotic else .05
 X=T-T0;x=V-T0;Y=H-mu;y=A-mu
 def metrics(z):
  u=z+mu
  if not robotic:u=np.clip(u,0,1)
  return np.mean((A-u)**2)
 meta=dict(kind=kind,unit=unit,fold=fold,m=m,p=p,train=len(T),test=len(V))
 P=Net(X,Y,x,y,[],lam=L)
 weights=np.array([np.linalg.svd(np.linalg.solve(np.linalg.cholesky(g),P.C[h]),compute_uv=False)[0]**2 for h,g in zip(P.groups,P.gram)])
 central=metrics(P.test@P.B)
 base=metrics(np.zeros_like(y))
 data=[]
 for arm in itertools.combinations(range(m),m//2):
  if m%2==0 and arm[0]!=0:continue
  arms=[list(arm),[j for j in range(m)if j not in arm]]
  t=time.perf_counter()
  P.arms=arms;P.zarms=[np.concatenate([P.groups[j] for j in a])for a in arms];P.link=1
  a,maps=fitted(P,cols,12)
  fitsec=time.perf_counter()-t
  q,f,_,_=P.apply(maps)
  count=np.nan
  if not robotic:
   def collect(Q):
    z=np.stack([Q[:,h].sum((1,2))for h in arms],1)
    assert np.all(z.astype('uint8')==z)
    return z.astype('uint8').astype(float)/((m//2)*d)
   U=collect(T);Z=collect(V)-U.mean(0);U=U-U.mean(0)
   count=metrics(Z@np.linalg.solve(U.T@U+L*len(T)*np.eye(2),U.T@Y))
  data.append(dict(**meta,arm=''.join(map(str,arm)),diff=abs(weights.sum()-2*weights[list(arm)].sum()),obj=a,mse=metrics(q),real=metrics(f),counts=count,fit=fitsec))
  if len(data)==1:
   us=P.timers(maps);t=time.perf_counter();D,b=splitfit(P,12);ft=time.perf_counter()-t
   z=np.zeros_like(y);r=z.copy();tasktime=0.
   for k in [b,2**p-1-b]:
    g=task(k,p);E=D[k][1]
    z[:,g],r[:,g],_,_=P.apply(E);tasktime+=len(g)*P.timers(E)/p
   early=metrics(z);earlyf=metrics(r)
 rows+=data
 opt=min(data,key=lambda a:a['obj']);bal=min(data,key=lambda a:a['diff']);bad=max(data,key=lambda a:a['diff'])
 summ.append(dict(**meta,base=base,central=central,shared=data[0]['mse'],bit=early,bitfloat=earlyf,mask=b,
                  count=data[0]['counts'],selected=opt['mse'],balance=bal['mse'],concentrate=bad['mse'],
                  random=np.mean([e['mse']for e in data]),us=us,bitus=tasktime,fixedfit=data[0]['fit'],fit=sum(e['fit']for e in data),bitfit=ft))
put('trans'+str(sh),summ);put('rewire'+str(sh),rows)
