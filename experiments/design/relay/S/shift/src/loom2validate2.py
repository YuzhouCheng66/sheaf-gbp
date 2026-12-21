from loom2minimax import *
from scipy.stats import t as student
import tarfile
from collections import defaultdict
def loadimg(tag,part):
 if tag in ('mnist','fashion'):return read(tag,part)
 def get(path):
  r=next(r for r in csv.DictReader((R/'loom2-more.csv').open())if r['file'].endswith(path))
  p=Path(r['file']);assert hashlib.sha256(p.read_bytes()).hexdigest()==r['sha256']
  return p
 if tag=='kmnist':
  with np.load(get('kmnist-'+('train' if part=='train'else 'test')+'-imgs.npz'))as f:return f['arr_0'].reshape(-1,784).astype(float)/255
 with tarfile.open(get('cifar-10-binary.tar.gz'),'r:gz')as tar:
  def frombin(name):
   y=np.frombuffer(tar.extractfile('cifar-10-batches-bin/'+name+'.bin').read(),'u1').reshape(10000,3073)
   return y[:,1:].reshape(-1,3,1024).mean(1)/255
  return np.vstack([frombin('data_batch_'+str(i))for i in range(1,6)])if part=='train'else frombin('test_batch')
def transitions():
 z=defaultdict(lambda:np.zeros((2,65,65)))
 for r in csv.DictReader((R/'loom2-trace.csv').open()):
  z[r['trace'],int(r['ms'])][int(r['test']),int(r['previous']),int(r['k'])]=int(r['n'])
 for (trace,ms),c in sorted(z.items()):
  yield trace,ms,c[0]/c[0].sum(),c[1]/c[1].sum()
def survival(p):return np.cumsum(p[:0:-1])[::-1]
def data(tag):
 tr=loadimg(tag,'train');te=loadimg(tag,'t10k');mu=tr.mean(0);tr-=mu
 l,U=np.linalg.eigh(tr.T@tr/len(tr));l=l[::-1].clip(min=0);U=U[:,::-1];del tr
 return te,mu,l,U
def run(tag):
 te,mu,l,U=data(tag);D=len(l);B=64;k=32;v=l[0];lam=l[:64]
 X=te-mu;y=X@U[:,:64];Y=y*y;V=np.sum(X*X,1);base=V.mean()/D
 W=np.r_[1.,np.full(k-1,.5),np.zeros(64-k)]
 head=lambda r:np.arange(64)<r
 def policy(w,b=64):return energy(l,v,b,w)
 def coeff(h):
  a=v/(v+lam*h)
  return 1-a*a,v*h*(lam/(v+lam*h))**2
 def curve(h):
  a,b=coeff(h)
  return np.r_[base,base-np.cumsum(Y.mean(0)*a-b)/D]
 def path(h):
  return np.r_[l.sum(),l.sum()-np.cumsum(lam**2*h/(v+lam*h))]/D
 def trial(h,r):
  a,b=coeff(h)
  return (V-Y[:,:r]@a[:r]+b[:r].sum())/D
 def pair(h1,h2):return .5*(trial(h1,1)+trial(h2,k))
 x,w,E,cert=minimax(l,v,B)
 laws={'uniform':survival(np.r_[0,np.ones(64)/64]),'endpoints':W,'one':head(1).astype(float),'wide':np.ones(64),'adversarial':w}
 designs={p:policy(law)for p,law in laws.items()};designs['robust']=x;designs['pca']=np.ones(64)
 oracle=[policy(head(i).astype(float)) for i in range(1,65)]
 perfect=np.r_[base,[curve(h)[i]for i,h in enumerate(oracle,1)]]
 opt=np.r_[l.sum()/D,(l.sum()-E)/D]
 rows=[]
 for label,h in designs.items():
  pr=path(h);qr=curve(h)
  for i in range(1,65):rows.append(dict(kind=tag,k=i,policy=label,**cert,base=base,static=qr[i],best=perfect[i],ratio=(pr[0]-pr[i])/(opt[0]-opt[i]),train=pr[i],known=opt[i]))
 assert abs(min(r['ratio']for r in rows if r['policy']=='robust')-cert['alpha'])<2.e-7
 links=[]
 for trace,ms,p,q in transitions():
  t=p.sum(0);u=q.sum(0);static=policy(survival(t))
  baseline=q.sum(0)@curve(static)
  def solve(P,Q):
   total=0.
   for pi,qi in zip(P,Q):
    if qi.sum()<1.e-15:continue
    z=survival(pi)
    h=policy(z)if z[0]>0 else static
    total+=qi@curve(h)
   return total
  def split(a,b):return np.stack([a[:b+1].sum(0),a[b+1:].sum(0)])
  prev=int(np.searchsorted(np.cumsum(p.sum(1)),.5))
  cut=np.argmin([solve(split(np.diag(t),s),split(np.diag(t),s))for s in range(1,64)])+1
  bit=solve(split(np.diag(t),cut),split(np.diag(u),cut))
  links.append(dict(kind=tag,trace=trace,ms=ms,width=u@np.arange(65),zero=u[0],static=baseline,robust=u@curve(x),plus=u@curve(policy(survival(t),65)),perfect=u@perfect,lag=solve(p,q),flag=solve(split(p,prev),split(q,prev)),bit=bit,prev=prev,cut=cut))
 Z=te-te.mean(0);emp=np.linalg.eigvalsh(Z.T@Z/len(Z))[::-1].clip(min=0)
 early=pair(oracle[0],oracle[k-1])
 def hindsight(b):return (emp.sum()-value(emp,v,energy(emp,v,b,W),W))/D
 def loss(h):return (curve(h)[1]+curve(h)[k])/2
 def estimate(h):return (path(h)[1]+path(h)[k])/2
 gain=[];predbest=(opt[1]+opt[k])/2
 def cross(fn,aim):
  return next((b for b in range(64,257) if fn(b)<=aim+1.e-13),-1)
 fits=cross(lambda b:estimate(policy(W,b)),predbest)
 actual=cross(lambda b:loss(policy(W,b)),early.mean())
 post=cross(hindsight,early.mean())
 for label,h in {**designs,'plus':policy(W,65),'int_early':None}.items():
  ab=(integer(l,v,B,head(1).astype(float)),integer(l,v,B,head(k).astype(float)))if h is None else(h,h)
  static=pair(*ab);d=static-early;rad=student.ppf(1-.05/8,len(d)-1)*d.std(ddof=1)/np.sqrt(len(d))
  # D is diagonal in this basis, with the sensor noise terms a known additive constant.
  c=lambda h1,h2:.5*(coeff(h1)[0]*head(1)+coeff(h2)[0]*head(k))
  dvec=c(oracle[0],oracle[k-1])-c(*ab)
  norm=lam@abs(dvec)/D
  train=.5*(path(ab[0])[1]+path(ab[1])[k])-predbest
  active=np.where(abs(dvec)>1.e-12)[0]
  if len(active):
   ys=y[:,active]/np.sqrt(lam[active]);shift=np.max(abs(np.linalg.eigvalsh(ys.T@ys/len(y))-1))
  else:shift=0.
  assert abs((Y.mean(0)-lam)@dvec/D+train-d.mean())<1.e-10
  gain.append(dict(kind=tag,policy=label,base=base,static=static.mean(),early=early.mean(),diff=d.mean(),lo=d.mean()-rad,hi=d.mean()+rad,post=hindsight(64),post1=hindsight(65),
    train=train,estimated=fits,cross=actual,postmatch=post,norm=norm,delta=train/norm if norm else 0,shift=shift,stress10=train-.1*norm))
 return rows,links,gain
if __name__=='__main__':
 ix=int(sys.argv[1]);r,n,f=run(['mnist','fashion','kmnist','cifar'][ix])
 for label,output in zip(['law','radio','cost'],[r,n,f]):save(label+str(ix),output)
