from branchbase import sys,put
from branchurnsolver import *
import zipfile,io
def read(j):
 if j==0:
  with zipfile.ZipFile('private/ia/signals.zip')as z:
   def load(k):
    return np.loadtxt(io.BytesIO(z.read(next(a for a in z.namelist()if a.endswith('/'+k)and '__MACOSX'not in a))))
   def arr(m):
    a=np.stack([load(m+'/Inertial Signals/body_'+s+'_'+k+'_'+m+'.txt') for s in ['acc','gyro'] for k in 'xyz'],-1)
    return np.concatenate((a,a*a),axis=-1)
   return arr('train'),arr('test'),load('test/subject_test.txt').astype(int)
 a=np.load('private/jo/PEMS'+['04','08'][j-1]+'.npz')['data'][:,:,0].astype(float)
 x=a[:,np.linspace(0,a.shape[1]-1,16,dtype=int)].reshape(-1,12,16)
 return x[:int(.7*len(x))],x[int(.8*len(x)):],np.arange(len(x)-int(.8*len(x)))//24
def moments(t):
 z=t.mean(1);h=(t-z[:,None]).reshape(-1,t.shape[-1])
 return z,h.T@h/len(h)
def params(t):
 mu=t.mean((0,1));sd=t.std((0,1))
 y,D=moments((t-mu)/sd)
 a,V=np.linalg.eigh(D);W=V/np.sqrt(np.maximum(a,1e-7))
 K=W.T@(y.T@y/len(y))@W
 l,Q=np.linalg.eigh(K)
 return mu,sd,W,Q[:,::-1],np.maximum(1e-8,l[::-1]),min(a)
def draw(x,n,rng):
 return x[np.arange(len(x))[None,:,None],rng.integers(x.shape[1],size=(n,len(x),8))]
def packed(x,s):return np.rint(x/s).clip(-127,127).astype(np.int8)
def codec(l,gs,x):
 V=np.eye(len(l),4)*np.sqrt(x);v=np.array(gs)
 U=schur(V,v)/np.sqrt(v);M=np.repeat(U,gs,axis=1)
 assert np.linalg.norm(U@np.diag(v)@U.T-V@V.T)<1e-8
 return M,U[:4].T,4*np.sqrt(1+(l[:,None]*M**2).sum(0))/127,4*np.sqrt(v+v*v*(l[:,None]*U**2).sum(0))/127,4*np.sqrt(np.maximum(x+l[:4]*x*x,1e-16))/127,l[:4]/(1+l[:4]*x)
def bench(call):
 vals=[]
 for j in range(5):
  t=perf_counter()
  for _ in range(200):call()
  vals.append((perf_counter()-t)*5000)
 return np.median(vals[1:])
def basis_model(l,gs):
 leaves=[Node(1,idx=i,tau=1)for i in range(8)];c=np.cumsum([0]+gs)
 e=Node(len(l),[Node(1,leaves[i:j])for i,j in zip(c,c[1:])])
 info,r,A=fit(e.mass,l)
 return info,[('robust',r),('full',A[-1]),('axes',e.mass),('common',np.array([8.,0,0,0]))]+[('informed',x)for x in A]
def centroid(t,x,rng):
 n,m,d=t.shape;z=t.reshape(-1,d)
 a=z[rng.choice(len(z),min(len(z),50000),replace=False)]
 C=a[rng.choice(len(a),256,replace=False)]
 def index(h):return np.argmin((C*C).sum(1)-2*(h@C.T),axis=-1).astype(np.uint8)
 def batch(y):return np.concatenate([index(h)for h in np.array_split(y,len(y)//2048+1)])
 for _ in range(14):
  ix=batch(a);cnt=np.bincount(ix,minlength=256)
  Q=np.stack([np.bincount(ix,weights=v,minlength=256)for v in a.T],1)
  sel=cnt>0;C[sel]=Q[sel]/cnt[sel,None]
 codes=batch(z).reshape(n,m);p=t.mean(1)
 Z=np.stack([np.bincount(codes.ravel(),weights=np.repeat(v,m),minlength=256)for v in p.T],1)
 Z/=np.bincount(codes.ravel(),minlength=256)[:,None]+2
 out=Z[codes];u=out.mean(1);C1=out.reshape(-1,d);G=C1.T@C1/len(C1);H=u.T@u/n;B=u.T@p/n
 dec=[np.linalg.solve(G+(k-1)*H+.00001*np.eye(d),B)for k in range(1,5)]
 return index,Z,dec,batch
def run(j,skew):
 name=['HAR','04','08'][j];gs=[5,1,1,1]if skew else [2]*4
 rng=np.random.default_rng(9400+j);t,v,units=read(j)
 start=perf_counter();mu,sd,W,Q,l,mn=params(t);P=W@Q;J=np.linalg.inv(P);d=len(l)
 tm=perf_counter()-start
 x=(v-mu)/sd;y,D=moments(x@P);h=x@P-y[:,None]
 noise=np.einsum('nti,ntj->nij',h,h)/x.shape[1]
 R=16;X=draw(x,R,rng)
 MSE0=np.mean(y*y);cuts=np.cumsum([0]+gs)[:-1]
 meta=dict(data=name,skew=skew,minw=mn,minprior=min(l),n=len(y),base=MSE0,prep=tm)
 info,settings=basis_model(l,gs);rows=[];details=[]
 def log(key,k,z,secs,us,A=None):
  if A is None:
   e=z-y;li=np.mean(e*e,axis=(0,2));lu=np.mean((e@J)**2,axis=(0,2))
  else:
   e=y@A.sum(0)-y
   def score(B):return np.mean((e@B)**2,1)+np.einsum('nij,ij->n',noise,sum((g@B)@(g@B).T for g in A))/d
   li=score(np.eye(d));lu=score(J)
  rows.append(dict(**meta,name=key,k=k,mse=li.mean(),raw=lu.mean(),gain=MSE0-li.mean(),fit=secs,us=us))
  for u in np.unique(units):
   details.append(dict(data=name,skew=skew,name=key,k=k,unit=u,n=sum(units==u),mse=li[units==u].mean(),raw=lu[units==u].mean()))
 for b,(method,x0)in enumerate(settings):
  tt=perf_counter();M,U,a,c,h,f=codec(l,gs,x0);E=P@M;ct=perf_counter()-tt
  def query():
   t0=packed((X[0,0]*E.T).sum(1),a)
   t1=packed(np.add.reduceat(t0*a,cuts),c)
   t2=packed((t1*c)@U,h)[:k]
   return (t2*h[:k]*f[:k])@J[:k]
  q=packed((X*E.T).sum(-1),a)
  w=packed(np.add.reduceat(q*a,cuts,axis=-1),c)
  out=packed((w*c)@U,h)*h*f
  for k in ([b-3]if method=='informed' else range(1,5)):
   pred=np.zeros((R,len(y),d));pred[:,:,:k]=out[:,:,:k]
   F=M[:k].T*f[:k]
   A=np.zeros((8,d,d));A[:,:,:k]=M.T[:,:,None]*F[:,None,:]
   us=bench(query)if method=='robust' else np.nan
   sec=tm+info['sec']+ct if method=='robust' else np.nan
   log(method,k,pred,sec,np.nan,A);log(method+'-i8',k,pred,sec,us)
 t0=perf_counter();index,Z,dec,batch=centroid(((t-mu)/sd)@P,X@P,rng)
 dt=perf_counter()-t0;ix=batch((X@P).reshape(-1,d)).reshape(X.shape[:-1])
 for k in range(1,5):
  def query():return Z[index(X[0,0,cuts[:k]]@P)].sum(0)@dec[k-1]@J
  log('vq',k,Z[ix[:,:,cuts[:k]]].sum(2)@dec[k-1],dt+tm,bench(query))
  A=np.repeat(np.diag(l/(1+8*l))[None],8,axis=0)
  log('all',k,None,0,0,A)
 return rows,details,[dict(**meta,**info)]
if __name__=='__main__':
 i=int(sys.argv[1]);r,b,f=run(i%3,i//3)
 for k,a in zip(('window','units','spec'),[r,b,f]):put(k+str(i),a)
