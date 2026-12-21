from jadebase import *
def prior(j,n):
 for desc,s,u,t,y,z,v,order in feed(j,n,['added','road']):
  name=desc['panel'];seed=int(desc['seed'])
  yield dict(domain=name,unit=desc['unit'],h=desc['h'],seed=seed),[(order[s[:,0]],y)],[(order[t[:,0]],v)],seed
 from iristransfer import samples
 for tag,task,seed,x,z,y,v,K,a,b in samples(j,n):
  p=x.mean(0);h=x.T@(y-y.mean())/len(y)
  top=np.argsort(-h*h/np.maximum(p*(1-p),1e-20),kind='stable')[:3]
  fn=lambda X:X[:,top]@np.array([4,2,1])
  yield dict(domain=tag,unit=task,h='scalar',seed=int(seed)),[(fn(x),y[:,None])],[(fn(z),v[:,None])],int(seed)
 if j<2:
  from irispower import load,nested,reorder
  seed=84101+j
  s,a=load(j);_,b=load(1-j)
  mu=s[3:].mean(0);sd=s[3:].std(0)
  def make(p):return p[:-3],(p[3:]-mu)/sd/np.sqrt(6.)
  x,y=make(s);X,V=make(a);Z,W=make(b)
  (_,comp),u,t,cost=nested(x,y,np.vstack([X,Z]),np.vstack([V,W]),seed,[1./3]*3)
  order=reorder(u[:,0],t[:,0],y,np.vstack([V,W]))
  train=order[u[:,0]]
  for p,q,k in [(j,V,t[:len(V),0]),(1-j,W,t[len(V):,0])]:
   yield dict(domain='power',unit=str(j+1)+str(p+1),h='vector',seed=seed),[(train,y)],[(order[k],q)],seed
if __name__=='__main__':
 j,n=map(int,sys.argv[1:3]);lib=dll(sys.argv[3]);out=[]
 for desc,tr,ev,seed in prior(j,n):
  out.extend(assess(lib,desc,model(tr),ev,seed))
 putj('prior'+str(j),out)
