"""Unit-energy linear sensing. Distributions over dimensionalities are independent of input."""
from loom2core import *
import gzip,hashlib
from scipy.stats import t
def read(name,part):
 with (R/'loom2-fetchimg.csv').open()as f:
  row=next(r for r in csv.DictReader(f)if r['name']==name and r['part']==part)
 data=Path(row['file']).read_bytes()
 assert hashlib.sha256(data).hexdigest()==row['sha256']
 return np.frombuffer(gzip.decompress(data)[16:],'u1').reshape(int(row['n']),784).astype(float)/255.
def unit(h,B):
 # Real equal-row-energy factor. Column gram equals diag(h).
 assert abs(h.sum()-B)<1.e-6 and len(h)<=B
 A=np.zeros((B,len(h)))
 A[:len(h)]=np.diag(np.sqrt(h))
 w=np.sum(A*A,axis=1)
 for step in range(B):
  i=w.argmax();j=w.argmin()
  if w[i]-w[j]<1.e-9:break
  c=np.sqrt(np.clip((1-w[j])/(w[i]-w[j]),0,1));s=np.sqrt(1-c*c)
  A[[i,j]]=np.array([[c,s],[-s,c]])@A[[i,j]]
  w[i],w[j]=1,w[i]+w[j]-1
 assert np.max(abs(A.T@A-np.diag(h)))<2.e-7 and np.max(abs((A*A).sum(1)-1))<2.e-7
 return A
def energy(lam,v,B,w):
 # known reward weights are survival probabilities, in nonincreasing order
 d=min(len(w),B);a=np.sqrt(w[:d]);z=v/np.maximum(lam[:d],1.e-15)
 level=(B+np.cumsum(z))/np.cumsum(a)
 h=np.zeros(len(w));h[:d]=np.maximum(0,a*level.min()-z)
 assert abs(h.sum()-B)<1.e-6 and np.max(np.diff(h),initial=0)<1.e-6
 return h
def integer(lam,v,B,w):
 a=lam[:len(w)]
 t=np.arange(B)
 inc=w[:,None]*a[:,None]**2*v/((v+a[:,None]*t)*(v+a[:,None]*(t+1)))
 order=np.argsort(-inc.ravel(),kind='stable')[:B]
 return np.bincount(order//B,minlength=len(w)).astype(float)
def value(lam,v,h,w):
 L=lam[:len(h)];return w@(L*L*h/(v+L*h))
def verify(lam,v,B,h,k,U,c,mu,x):
 A=unit(h,B);d=len(h);Q=U[:,:d];a=lam[:d]
 W=(a/(v+a*h))[:,None]*A.T
 obs=(x-mu)@Q@A.T
 ref=np.linalg.solve(np.diag(1./a)+A.T@A/v,A.T/v)
 assert np.max(abs(W-ref))<1.e-7
 assert np.max(abs(W-np.linalg.solve(A@np.diag(a)@A.T+v*np.eye(B),A*a).T))<1.e-7
 pred=(obs@W[:k].T)@Q[:,:k].T
 actual=(((x-mu)-pred)**2).sum(1)+v*np.sum(W[:k]**2)
 assert np.max(abs(actual-c))<1.e-5
 sensor=A@Q.T;decoder=W[:k].T;out=Q[:,:k].T
 timings=[]
 for _ in range(15):
  start=clock()
  _=(((x-mu)@sensor.T)@decoder)@out+mu
  timings.append((clock()-start)/len(x))
 return np.median(timings)*1.e6,sensor.nbytes+decoder.nbytes+out.nbytes+mu.nbytes
def run(tag):
 train=read(tag,'train');test=read(tag,'t10k');mu=train.mean(0);train-=mu
 t0=clock()
 l,U=np.linalg.eigh(train.T@train/len(train));l=l[::-1].clip(min=0);U=U[:,::-1]
 fit=clock()-t0;del train
 x=test-mu;var=(x*x).sum(1);proj=(x@U[:,:256])**2
 y=test-test.mean(0);emp=np.linalg.eigvalsh(y.T@y/len(y))[::-1].clip(min=0)
 rows=[];stats=[]
 for B,mult in itertools.product([16,32,64,128,256],[.01,.1,1.,10.,100.]):
  v=l[0]*mult;k=min(B,32);pair=np.r_[1.,np.full(k-1,.5)]
  meta=dict(kind=tag,B=B,k=k,mult=mult,v=v,energy=l.sum(),eigentime=fit,base=var.mean()/784)
  def evalh(h,r):
   h=h[:r];p=l[:r];a=v/(v+p*h)
   return var+proj[:,:r]@(a*a-1)+v*np.sum(h*(p/(v+p*h))**2)
  scores={}
  for label in ['early','late','plus','twomore','full','pca','uniform','int_early','int_late','low']:
   b=B+int(label=='plus')+2*int(label=='twomore')
   start=clock();common=energy(l,v,b,pair)
   if label=='int_late':common=integer(l,v,b,pair)
   if label=='full':common=energy(l,v,b,np.ones(b))
   if label=='pca':common=np.ones(b)
   if label=='uniform':common=np.full(k,b/k)
   if label=='low':common=np.r_[float(b),np.zeros(k-1)]
   info=[];times=[];sizes=[]
   for r in [1,k]:
    if label=='early':h=energy(l,v,b,np.ones(r))
    elif label=='int_early':h=integer(l,v,b,np.ones(r))
    else:h=common
    loss=evalh(h,r);g=value(l,v,h[:r],np.ones(r))
    if B==64 and mult==1. and label in ['early','late','plus','full','pca','int_late','int_early']:
     us,size=verify(l,v,b,h,r,U,loss[:64],mu,test[:64]);times.append(us);sizes.append(size/1024)
    info.append((loss,g,sum(h>1.e-8),h[0]))
   mse=(info[0][0]+info[1][0])/(2*784)
   rows.append(dict(**meta,policy=label,probes=b,mse=mse.mean(),psnr=-10*np.log10(mse.mean()),loss1=info[0][0].mean()/784,lossk=info[1][0].mean()/784,
     tr_gain=(info[0][1]+info[1][1])/2,used1=info[0][2],usedk=info[1][2],h1=info[0][3],hk=info[1][3],us=np.mean(times)if times else '',kib=np.mean(sizes)if sizes else ''))
   scores[label]=mse
  def fitted(b):return (evalh(energy(l,v,b,pair),1)+evalh(energy(l,v,b,pair),k)).mean()/(2*784)
  def hindsight(b):return (emp.sum()-value(emp,v,energy(emp,v,b,pair),pair))/784
  best=scores['early'].mean()
  for f in ['late','plus','int_early','int_late','full','uniform','pca']:
   xdiff=scores[f]-scores['early'];avg=xdiff.mean()
   rad=xdiff.std(ddof=1)/np.sqrt(len(xdiff))*t.ppf(1-.05/8,len(xdiff)-1)
   o=dict(**meta,ref=f,diff=avg,lo=avg-rad,hi=avg+rad,win=np.mean(xdiff>0))
   if f=='late':
    o.update(post=hindsight(B),post1=hindsight(B+1),postdiff=hindsight(B)-best,post1diff=hindsight(B+1)-best)
    for name,fn in [('fit',fitted),('oracle',hindsight)]:
     crossing=next((b for b in range(B,B*4+1)if fn(b)<=best),None)
     o[name+'_match']=crossing if crossing is not None else -1
   stats.append(o)
  assert rows[-10]['tr_gain']>=rows[-9]['tr_gain']-1.e-8
  assert rows[-9]['tr_gain']>=rows[-2]['tr_gain']-1.e-8
  print(tag,B,mult,flush=True)
 return rows,stats
if __name__=='__main__':
 ix=int(sys.argv[1]);rr,ss=run(['mnist','fashion'][ix])
 save('image'+str(ix),rr);save('imgstat'+str(ix),ss)
