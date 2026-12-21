from glassfit import *
def cv(X,Y,dual=False):
 a=10.**np.arange(-3,4,dtype=float)
 weights=np.stack([np.tile([i,j],X.shape[1]//2)for i,j in itertools.product(a,a)]) if dual else np.tile(a[:,None],(1,X.shape[1]))
 def path(x,y,w):
  u,v=x.mean(0),y.mean(0);s=x.std(0).clip(.05);x=(x-u)/s
  lhs=x.T@x+np.eye(len(s))*len(x)*w[:,None,:]
  B=np.linalg.solve(lhs,np.broadcast_to(x.T@(y-v),(len(w),len(s),y.shape[1])))/s[None,:,None]
  return B,v-u@B
 scores=0
 for g in range(4):
  keep=np.arange(len(X))%4!=g
  B,v=path(X[keep],Y[keep],weights)
  scores=scores+np.square((X[~keep]@B+v[:,None,:]).clip(0,1)-Y[~keep]).sum((1,2))
 j=scores.argmin();B,v=path(X,Y,weights[j:j+1])
 return B[0],v[0],j
def logistic(X,y):
 m=X.mean(0);s=X.std(0).clip(.05);x=np.c_[(X-m)/s,np.ones(len(X))]
 def loss(z):
  b=z.reshape(x.shape[1],-1);q=x@b;g=b.copy();g[-1]*=.1
  return (np.logaddexp(0.,q)-y*q).sum()+(b*g).sum(),(x.T@(expit(q)-y)+2*g).ravel()
 sol=minimize(loss,np.zeros(x.shape[1]*y.shape[1]),jac=True,method='L-BFGS-B',options=dict(maxiter=300,ftol=1e-10))
 assert sol.success
 b=sol.x.reshape(x.shape[1],-1);return b[:-1]/s[:,None],b[-1]-(m/s)@b[:-1],sol.nit
def run(b,d,z):
 Y,mask,_=d;C,T=np.flatnonzero(mask),np.flatnonzero(~mask);plans=frozen(b)
 y=Y[:,T].reshape(len(Y),-1);jobs=[]
 def plan():return greedy(model(Y,'coas'),C,T)[0]
 W,dt=measure(plan,3);assert np.array_equal(W,plans['coas'])
 for policy in ['pair','coas']:
  Q=plans[policy]
  for name in (['cridge','logit','ridge','dual'] if policy=='pair' else ['cridge','logit']):
   x=Y[:,Q].reshape(len(Y),-1)if name=='ridge' else counts(Y,Q)
   (B,h,param),ft=measure(lambda:logistic(x,y) if name=='logit' else cv(x,y,name=='dual'),3)
   jobs.append((name,policy,Q,B,h,param,ft))
 Z,v,seconds=z;assert np.array_equal(mask,v)
 y=Z[:,T].reshape(len(Z),-1);out=[]
 for name,policy,Q,B,h,param,ft in jobs:
  x=Z[:,Q].reshape(len(Z),-1)if name=='ridge' else counts(Z,Q)
  fn=lambda x:expit(x@B+h) if name=='logit' else (x@B+h).clip(0,1)
  out.append(metrics(b,name,policy,Q,y,seconds,np.ascontiguousarray(x),fn,ft,dt if policy=='coas' else 0.,0.,size((B,h)),0.,param))
 return out
if __name__=='__main__':launch(run,'reg')
