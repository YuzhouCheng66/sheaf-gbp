"""CROWN fixed seven-node conditional forecasts. No test outcomes in this program."""
import numpy as np,csv,itertools,time,math
from pathlib import Path
from scipy.special import expit
R=Path("results/shift");P=Path("private/crown")
def save(tag,rows):
 with (R/('crown-'+tag+'.csv')).open('x')as f:
  w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
 print(tag,len(rows),flush=True)
def tab(tag):
 with (R/('crown-'+tag+'.csv')).open()as f:return list(csv.DictReader(f))
def transform(x,s):return (x>=3 if s=='pos' else x<=1).astype(int)
V=np.array(list(itertools.product(range(2),repeat=7)))
Z=V[:16,3:]
def code(X):return X@(2**np.arange(X.shape[1]-1,-1,-1))
shapes={'raw':np.eye(4,dtype=int),'pair':np.array([[1,1,0,0],[0,0,1,1]]).T,'cross':np.array([[1,0,1,0],[0,1,0,1]]).T,'total':np.ones((4,1),int)}
labels={k:np.unique(Z@v,axis=0,return_inverse=True)[1].ravel() for k,v in shapes.items()}
def tree(A,sib):
 def law(i):
  w=1<<len(i)
  return (np.bincount(code(A[:,i]),minlength=w)+2/w)[code(V[:,i])]/(len(A)+2)
 prob=law([0])
 for a,b,c in [(0,1,2),(1,3,4),(2,5,6)]:
  if sib:prob*=law([a,b,c])/law([a])
  else:prob*=law([a,b])*law([a,c])/law([a])**2
 assert abs(prob.sum()-1)<1.e-10 and min(prob)>0
 return prob
def affine(X,Y,U,reg=0.,weights=None):
 v=(np.ones(len(X))/len(X))if weights is None else weights
 m=v@X;t=v@Y;H=(X-m).T*v
 W=np.linalg.solve(H@(X-m)+np.eye(X.shape[1])*(reg+1.e-10),H@(Y-t))
 return (U-m)@W+t
def logpred(X,Y,U,r):
 A=np.c_[np.ones(len(X)),X];B=np.c_[np.ones(len(U)),U];W=np.zeros((A.shape[1],3))
 D=np.diag([1.e-5]+[r]*(len(W)-1))
 for _ in range(40):
  pred=expit(A@W);grad=A.T@(pred-Y)+D@W
  Hess=np.einsum('ni,nj,nk->kij',A,A,pred*(1-pred),optimize=True)+D[None]
  step=np.linalg.solve(Hess,grad.T[:,:,None])[:,:,0].T
  W-=step/max(1.,abs(step).max()/3)
  if abs(step).max()<1.e-8:break
 assert abs(step).max()<1.e-6
 return expit(B@W)
def models(A):
 X=A[:,3:];Y=A[:,:3];id=code(X)
 result={};meta=[];clock=time.perf_counter_ns
 def store(k,u,kind,start):
  assert u.shape==(16,3) and np.isfinite(u).all()
  result[k]=u.clip(0,1);meta.append(dict(method=k,kind=kind,fit=(clock()-start)/1.e6))
 store('prior',np.broadcast_to((Y.sum(0)+1)/(len(A)+2),(16,3)),'total',clock())
 for key,U in shapes.items():
  t=clock();store(key,affine(X@U,Y,Z@U),key,t)
  t=clock();ix=labels[key];K=ix.max()+1
  cnt=np.bincount(ix[id],minlength=K);C=np.zeros((K,3));np.add.at(C,ix[id],Y)
  store('cell'+key,((C+1)/(cnt[:,None]+2))[ix],key,t)
  F=np.arange(len(X))%4;grid=[.125,1,8,64];A0=X@U;Z0=Z@U
  for mode in ['log','ridge']:
   def train(j,r):
    return logpred(A0[j],Y[j],Z0,r) if mode=='log' else affine(A0[j],Y[j],Z0,r/j.sum()).clip(0,1)
   t=clock();v=[sum(np.square(train(F!=j,r)[id[F==j]]-Y[F==j]).sum() for j in range(4))for r in grid]
   store(mode+key,train(F>=0,grid[np.argmin(v)]),key,t)
 for kind in ['tree','sibling']:
  t=clock();p=tree(A,kind=='sibling')
  w=p.reshape(8,16).sum(0);b=(p[:,None]*V[:,:3]).reshape(8,16,3).sum(0)/w[:,None]
  store(kind,b,'raw',t)
  t=clock();g=affine(Z,b,Z,weights=w)
  store(kind+'G',g,'raw',t)
  t=clock();ix=labels['pair'];I=np.eye(9)[ix]
  store(kind+'C',((I.T@(w[:,None]*b))/(I.T@w)[:,None])[ix],'pair',t)
  t=clock();M=Z@shapes['pair']
  store(kind+'CG',affine(M,b,M,weights=w),'pair',t)
 p=tree(A,False);w=p.reshape(8,16).sum(0);a=result['tree']
 val=lambda k:float(w@np.square(result[k]-a).mean(1))
 return meta,result,dict(nonlin=val('treeG'),count=val('treeC'),countlinear=val('treeCG'))
def main():
 data=np.load(P/'sst-train.npy')[:,3:];out=[]
 for s in ['pos','neg']:
  for rep in range(32):
   seq=np.random.default_rng(723016+rep).permutation(len(data))
   for n in ([64,256,len(data)]if rep==0 else [64,256]):
    A=transform(data[seq[:n]],s);meta,h,r=models(A)
    for z in meta:
     out.append(dict(side=s,rep=rep,n=n,**z,**r,table=' '.join(str(v)for v in h[z['method']].ravel())))
 save('predict',out)
if __name__=='__main__':main()
