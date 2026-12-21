from lyrespeed import *
from scipy.optimize import linprog
def calibration(desc,raw):
 d=str(desc['panel']);g=int(desc['unit'])
 if d not in raw:
  if d in ['04','08']:
   X=np.load('private/jo/PEMS'+d+'.npz')['data'][:,:,0]
  else:
   r=next(z for z in csv.DictReader(open('results/shift/lyre-source0.csv'))if z['district']==d)
   X=np.load(io.BytesIO(zipfile.ZipFile('private/lyre/'+d+'.zip').read(r['file'])))[:,:,0]
  groups=np.random.default_rng(98600+int(d)).permutation(X.shape[1])[:X.shape[1]//6*6].reshape(-1,6)
  raw[d]=(X.astype(float),groups)
 X,groups=raw[d];a=X[:int(.7*len(X)),groups[g]];b=X[int(.7*len(X)):int(.8*len(X)),groups[g]]
 def get(a):
  ok=np.isfinite(a).all(1)
  if d in ['11','12']:ok&=(a!=0).all(1)
  q=ok[:-3]&ok[3:];x=a[:-3][q];v=a[3:][q]
  return x,np.column_stack((v,v.sum(1)))
 x,y=get(a);u,v=get(b)
 return x,u,(v-y.mean(0))/y.std(0)*np.sqrt([1/6]*6+[1])
def lottery(A):
 n=len(A)
 ans=linprog(np.r_[np.zeros(n),-1.],A_ub=np.column_stack([-A.T,np.ones(3)]),b_ub=np.zeros(3),A_eq=np.r_[np.ones(n),0][None,:],b_eq=[1.],method='highs-ds',bounds=[(0,None)]*n+[(None,None)])
 assert ans.success
 z=np.maximum(ans.x[:-1],0);z=z/z.sum()
 assert sum(z>1e-7)<=3 and min(z@A)>=min(A[0])-1e-6
 return z
def heads(desc,r,x,y,u,c,v,w,Y,V):
 t=time.perf_counter()
 leaves,L=lookup(int(r['branch']),r['word'],'all')
 B=lambda a:(a==leaves).astype(int)
 prior=np.array([float(r['d'+k])for k in '123'])
 weights=1<<np.arange(5,-1,-1)
 tables0=tables(L[B(x)@weights],Y)
 def profiles(a,target):
  bits=B(a);tup=bits@weights
  def scores(b):
   s=L[b]
   return np.stack([np.sum(2*target*q[s>>k]-q[s>>k]**2,axis=1)for k,q in zip((2,1,0),tables0)],1)/prior
  now=scores(tup);changes=[]
  for i in range(6):
   low=tup-bits[:,i]*weights[i]
   changes.append(scores(low+weights[i])-scores(low))
  return now.mean(0),bits,changes
 _,_,changes=profiles(x,Y)
 q=np.array([(a,b,6-a-b) for a in range(7)for b in range(7-a)])/6
 q=np.vstack([q,prior/prior.sum()])
 params=[]
 for i in range(6):
  z=(y[:,i]-y[:,i].mean())/y[:,i].std()
  knots=np.quantile(z,np.arange(1,20)/20)
  A=np.column_stack([np.ones(len(z)),z,np.maximum(z[:,None]-knots,0)])
  W=np.linalg.solve(A.T@A+len(z)*.0001*np.eye(A.shape[1]),A.T@changes[i])
  params.append((y[:,i].mean(),y[:,i].std(),knots,W))
 def candidate(analog,idx,truth):
  base,bits,delta=profiles(idx,truth);arms=[base[None,:]];banks=[base[None,:]]
  for i,(m,s,knots,W) in enumerate(params):
   z=(analog[:,i]-m)/s
   A=np.column_stack([np.ones(len(z)),z,np.maximum(z[:,None]-knots,0)])
   H=(A@W@q.T)>0
   J=z[:,None]>=knots
   for Z,dest in [(H,arms),(np.column_stack([J,~J]),banks)]:
    dest.append(base+(Z.astype(float)-bits[:,i,None]).T@delta[i]/len(z))
  return np.vstack(arms),np.vstack(banks)
 G,H=candidate(u,c,v)
 mean_idx=np.r_[0,29*np.arange(1,7)]
 choices={'none':np.eye(1,len(G))[0],'mix':lottery(G),'one':np.eye(len(G))[G.min(1).argmax()],'meanprice':lottery(G[mean_idx]),'threshold':lottery(H)}
 elapsed=time.perf_counter()-t
 A,Z=candidate(w[1],w[0],V)
 priorloss=np.mean((V*V).sum(1))
 assert np.max(abs(priorloss-A[0]*prior-np.array([float(r['l'+k])for k in '123'])))<1e-8
 for name,b in choices.items():
  C,D=(H,Z)if name=='threshold'else ((G[mean_idx],A[mean_idx])if name=='meanprice'else (G,A))
  pr=b@D
  yield dict(panel=desc['panel'],unit=desc['unit'],h=r['h'],init=r['method'],rule=name,support=int(sum(b>1.e-7)),active=1-b[0],calib=min(b@C),test=min(pr),avg=priorloss-np.mean(pr*prior),gamma=np.max(abs(C-D)),sec=elapsed)
if __name__=='__main__':
 j,n=map(int,sys.argv[1:3]);out=[];raw={}
 for tag,pan in [('exact',panels(j,n)),('speed',transfer(j,n))]:
  src=list(csv.DictReader(open('results/shift/lyre-'+tag+str(j)+'.csv')))
  for desc,x,z,Y,V,y,w in pan:
   check,u,v=calibration(desc,raw);assert np.array_equal(check,y)
   q=np.quantile(y,[1/3,2/3],axis=0);c=(u>=q[0]).astype(int)+(u>=q[1])
   for r in src:
    if r['kind']!='all' or r['method']=='full' or desc['panel']!=r['panel']or desc['unit']!=int(r['unit']):continue
    col=slice(0,6)if r['h']=='0'else slice(6,7)
    out.extend(heads(desc,r,x,y,u,c,v[:,col],(z,w),Y[:,col],V[:,col]))
 put('heads'+str(j),out)
