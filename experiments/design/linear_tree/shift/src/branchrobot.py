from branchbase import *
i=int(sys.argv[1]);split=i%2;arms=[] if (i//2)%2==0 else [[0,1,2],[3,4,5,6]]
X,Y,x,y,meta=robot(split)
if i>=4:
 X=X[:,1::2];x=x[:,1::2];Y=Y[:,::2];y=y[:,::2]
 if arms:arms=[[0,1],[2]]
P=Net(X,Y,x,y,arms);N=2**P.p-1;rows=[];details=[];allfit=[]
tic=time.perf_counter();f,m=splitfit(P,18);secs=time.perf_counter()-tic
def part(b):return [b,N-b]
def tail(B,r):
 s=np.linalg.svd(B,compute_uv=False);return float(s[r:]@s[r:])
def bounds(z):
 cols=task(z,P.p);B=P.B[:,cols];R=P.R
 raw=-np.sum(B*P.C[:,cols]);v=P.D.T@B;D=P.D
 e=[(a,P.leaf)for a in P.groups]+[(a,P.link)for a in P.zarms]
 single=max(tail(np.linalg.cholesky(np.linalg.inv(P.inv[np.ix_(g,g)])).T@B[g],r)for g,r in e)
 accum=sum(tail(v[g],P.leaf)for g in P.groups)
 if arms:accum=max(accum,sum(tail(v[g],P.link)for g in P.zarms))
 # Compare alternative blockwise upper certificates by the tangent to omitted covariance
 a=P.eigs[0]*(1-1e-10);d=a*(D@D.T)
 lb=max(single,accum*a)
 for b0 in [np.linalg.multi_dot(f[z][1]),B]:
  rem=R-d
  T=P.C[:,cols]-rem@b0
  u=-np.sum(b0*(rem@b0))
  for g in P.groups:
   V=np.linalg.solve(np.linalg.cholesky(d[np.ix_(g,g)]),T[g])
   u+=tail(V,P.leaf)-np.sum(V*V)
  lb=max(lb,u-raw)
 excess=f[z][0]-raw
 assert -1e-7<=lb<excess+1e-6,(z,lb,excess)
 return dict(mask=z,central=raw,loss=f[z][0],excess=excess,cut=single,lower=lb)
cert=[bounds(z)for z in range(1,N+1)]
for n in range(1,(N+1)//2):
 tot=0;real=0
 for z in part(n):
  q,l,_,_=P.apply(f[z][1]);actual=y[:,task(z,P.p)]
  tot+=np.sum(np.mean((q-actual)**2,axis=0))/P.p
  real+=np.sum(np.mean((l-actual)**2,axis=0))/P.p
 allfit.append(dict(mask=n,fit=(f[n][0]+f[N-n][0])/P.p,int8=tot,f64=real,chosen=int(n==m)))
def evalm(name,masks,network=P,fit=None,settings=None):
 q=np.zeros_like(y);l=np.zeros_like(y)
 tt=tr=cost=cl=cu=0
 for z in masks:
  cols=task(z,P.p)
  val,maps=fit[z]if fit is not None else fitted(network,cols,**settings)
  tr+=val/P.p
  Q,L,clip1,clip2=network.apply(maps);q[:,cols]=Q;l[:,cols]=L
  tt+=network.timers(maps)*len(cols)/P.p
  cost+=len(cols)*(maps[0].shape[1]+(maps[1].shape[1]if network.arms else 0))/P.p
  cl+=len(cols)*clip1/P.p;cu+=len(cols)*clip2/P.p
 rows.append(dict(name=name,mask=masks[0],bytes=cost,us=tt,train=1+tr,int8=np.mean((q-y)**2),f64=np.mean((l-y)**2),clip1=cl,clip2=cu))
 for j in range(P.p):
  details.append(dict(name=name,j=j,int8=np.mean((q[:,j]-y[:,j])**2),f64=np.mean((l[:,j]-y[:,j])**2)))
evalm('early',part(m),fit=f)
evalm('late',part(m),settings=dict(it=0,freeze=f[N][1][0]))
evalm('none',[N],fit=f)
evalm('id',[1<<j for j in range(P.p)],fit=f)
evalm('natural',part(7 if i<4 else 3),fit=f)
for typ in ['axis','pca','local','svd']:
 evalm(typ,[N],settings=dict(it=0,mode=typ))
 evalm(typ+'-task',part(m),settings=dict(it=0,mode=typ))
if i<4:
 ff={z:fitted(P,task(z,P.p),18,tuple(task(z,P.p)))for z in part(m)}
 evalm('exclude',part(m),fit=ff)
for label,k,b in [('extra',2,2),('double',2,4),('raw',3,15)]:
 Z=Net(X,Y,x,y,arms,k,b)
 evalm(label,[N],Z,settings=dict(it=24))
meta.update(split=split,tree=int(bool(arms)),odd=int(i>=4),mask=m,mean=np.mean(y*y),central=np.mean((P.test@P.B-y)**2),secs=secs,alpha=P.eigs[0],beta=P.eigs[-1],proof=(cert[N-1]['lower']-cert[m-1]['excess']-cert[N-m-1]['excess'])/P.p)
for name,table in [('models',rows),('details',details),('splits',allfit),('cert',cert),('meta',[meta])]:
 put(name+str(i),table)
print(i,meta,flush=True)
