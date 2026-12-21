from loom2validate2 import *
from scipy.stats import t as student
def sweep(tag):
 te,mu,l,U=data(tag);D=len(l);B=64;lam=l[:64]
 X=te-mu;y=X@U[:,:64];Y=y*y;V=(X*X).sum(1);base=V.mean()/D
 norm=l[0]
 W=np.r_[1.,np.full(31,.5),np.zeros(32)]
 conf=[];link=[];noise=[]
 def mserow(h,k):
  a=v/(v+lam*h);b=v*h*(lam/(v+lam*h))**2
  return (V-Y[:,:k]@(1-a[:k]**2)+b[:k].sum())/D
 def schedule(h):
  a=v/(v+lam*h);b=v*h*(lam/(v+lam*h))**2
  return np.r_[base,base-np.cumsum(Y.mean(0)*(1-a*a)-b)/D]
 def design(w,b=64):return energy(l,v,b,w)
 for z in [.01,.1,1.,10.,100.]:
  v=norm*z
  oracle=[design((np.arange(64)<i).astype(float)) for i in range(1,65)]
  perfect=np.r_[base,[schedule(h)[i]for i,h in enumerate(oracle,1)]]
  adapt=(mserow(oracle[0],1)+mserow(oracle[31],32))/2
  for err in [0,.05,.1,.15,.2,.25,.3,.35,.4,.45,.5]:
   w1=np.r_[1.,np.full(31,err),np.zeros(32)];w2=np.r_[1.,np.full(31,1-err),np.zeros(32)]
   h1=schedule(design(w1));h2=schedule(design(w2))
   informed=((h1[1]+h2[32])*(1-err)+(h1[32]+h2[1])*err)/2
   naive=((schedule(oracle[0])[32]+schedule(oracle[31])[1])*err/2+adapt.mean()*(1-err))
   noise.append(dict(kind=tag,mult=z,err=err,optimal=informed,naive=naive,static=schedule(design(W))[[1,32]].mean(),plus=schedule(design(W,65))[[1,32]].mean()))
  if z==1.:
   for b in range(64,97):
    h=design(W,b);r=(mserow(h,1)+mserow(h,32))/2
    diff=r-adapt
    delta=diff.mean();rad=student.ppf(1-.05/(2*33*4),len(te)-1)*diff.std(ddof=1)/np.sqrt(len(te))
    train=(value(l,v,oracle[0],(np.arange(64)<1).astype(float))+value(l,v,oracle[31],(np.arange(64)<32).astype(float)))/2-value(l,v,h,W)
    conf.append(dict(kind=tag,b=b,train=train/D,avg=delta,lo=delta-rad,hi=delta+rad))
  for name,ms,p,q in transitions():
   if ms!=20:continue
   w=survival(p.sum(0));s=design(w);target=q.sum(0)
   lag=sum(qi@schedule(design(survival(pi))if pi[1:].sum()>0 else s)for pi,qi in zip(p,q))
   link.append(dict(kind=tag,mult=z,name=name,static=target@schedule(s),plus=target@schedule(design(w,65)),perfect=target@perfect,lag=lag))
 return conf,link,noise
if __name__=='__main__':
 i=int(sys.argv[1]);result=sweep(['mnist','fashion','kmnist','cifar'][i])
 for f,rows in zip(['break','mult','noisy'],result):save(f+str(i),rows)
