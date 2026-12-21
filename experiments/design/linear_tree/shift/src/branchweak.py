from branchwindows import *
import branchvq as bv
from scipy.optimize import minimize_scalar
from scipy.special import ndtr
from scipy.stats import norm
sh,n=map(int,sys.argv[1:])
rows=[];gs=[2]*4
def eta(a):return np.sqrt((a/(bv.mc-1))**2+2*((1+a*a)*ndtr(-a)-a*norm.pdf(a)))
for job in range(sh,48,n):
 bv.d=d=[6,16,24][job%3];lam=[.01,.025,.05,.25][job//3%4];seed=271+job//12
 l=np.repeat(lam,d);info,settings=basis_model(l,gs);x=settings[0][1]
 M,U,s,c,h,f=codec(l,gs,x)
 s*=31.75;c*=31.75;h*=31.75
 ref=np.fromstring(info['oracle'],sep=' ');up=np.fromstring(info['oracle_up'],sep=' ')
 real=np.cumsum(lam**2*x/(1+lam*x))
 rng=np.random.default_rng(991188+job)
 def gen(N):
  Y=rng.normal(size=(N,d))*np.sqrt(lam)
  return Y,Y[:,None]+rng.normal(size=(N,8,d))
 Y,X=gen(49152);T,B=gen(12288);Y=X.mean(1)*lam/(lam+.125)
 rng=np.random.default_rng(seed)
 for b in [2]:
  bv.mc=2**b;a=minimize_scalar(eta,bounds=(.1,6.),method='bounded').x
  D=eta(a)*(((s.reshape(-1,2).sum(1)+c)@abs(U))+h)
  bound=(real-np.cumsum((D*f)**2))/up
  def quant(y,u):
   z=y/(u*a);v=np.rint((z.clip(-1,1)+1)*(bv.mc-1)*.5).astype(np.uint8)
   return (v*(2./(bv.mc-1))-1)*(u*a)
  def signals(Z):
   q=quant((Z*M.T).sum(-1),s)
   r=quant(q.reshape(-1,4,2).sum(2),c)
   return r,quant(r@U,h)*f
  def save(method,pred,k,sec,storage=0,diff=np.nan):
   vals=np.sum((2*Y-pred)*pred,axis=1)
   rows.append(dict(job=job,d=d,lam=lam,seed=seed,b=b,k=k,name=method,gain=vals.mean(),se=vals.std()/np.sqrt(len(Y)),ratio=vals.mean()/ref[k-1],cert=bound[k-1],ideal=real[k-1]/ref[k-1],degradation=diff,gap=real[k-1]-vals.mean(),time=sec,storage=storage,a=a))
  R,G=signals(X);H=(X*M.T).sum(-1).reshape(-1,4,2).sum(2)@U*f
  for k in range(1,5):
   y=np.zeros_like(Y);y[:,:k]=G[:,:k]
   save('scalar',y,k,info['sec'],M.nbytes+U.nbytes+s.nbytes+c.nbytes+h.nbytes+f.nbytes,np.mean(np.sum((G[:,:k]-H[:,:k])**2,axis=1)))
  p0=signals(B)[1]
  for k in range(1,5):
   cf=bv.fit(p0[:,:k],B.mean(1)*lam/(lam+.125))
   save('refit',G[:,:k]@cf,k,0)
  for model in ['four','eight','raw','head']:
   start=perf_counter();mem=0
   if model=='head':
    r,_=signals(B);C=bv.fit(r,T);test=R@C;mem+=C.nbytes+M.nbytes
   else:
    leaf=bv.VQ(B[:,0],None if model=='raw'else B[:,0]*lam/(1+lam),rng);mem+=leaf.size()
    if model=='four':
     r=leaf.predict(B[:,::2]).mean(1);v=leaf.predict(X[:,::2]).mean(1)
    else:
     L=leaf.predict(B).reshape(-1,4,2,d).mean(2)
     V=leaf.predict(X).reshape(-1,4,2,d).mean(2)
     relay=bv.VQ(L[:,0],None if model=='raw'else B[:,:2].mean(1)*lam/(lam+.5),rng);mem+=relay.size()
     r=relay.predict(L).mean(1);v=relay.predict(V).mean(1)
    C=bv.fit(r,B.mean(1)*lam/(lam+.125));test=v@C;mem+=C.nbytes
   train=r@C;y=np.zeros_like(Y)
   for k in range(1,5):
    q=bv.VQ(train,None,rng);mem+=q.size()
    train=train-q.predict(train);y+=q.predict(test-y)
    save(model,y,k,perf_counter()-start,mem)
  MA,UA,sa,ca,ha,fa=codec(l,gs,settings[2][1])
  def axes(Z):
   q=quant((Z*MA.T).sum(-1),31.75*sa)
   r=quant(q.reshape(-1,4,2).sum(2),31.75*ca)
   return r,quant(r@UA,31.75*ha)*fa
  R,G=axes(X)
  for k in range(1,5):
   y=np.zeros_like(Y);y[:,:k]=G[:,:k]
   save('axes',y,k,0)
   y=np.zeros_like(Y);c0=0
   for j in range(k):
    c1=min(c0+b,d)
    y[:,c0:c1]=np.sign(X[:,2*j,c0:c1])*np.sqrt(2/np.pi)*lam/np.sqrt(1+lam)
    c0=c1
   save('sign',y,k,0)
  for model in ['rfour','reight','axishead']:
   start=perf_counter();mem=0
   if model=='axishead':
    r,_=axes(B);v=R
   else:
    leaf=bv.VQ(B[:,0],B[:,0]*lam/(1+lam),rng);mem+=leaf.size()
    O=np.stack([np.linalg.qr(rng.normal(size=(d,d)))[0] for _ in range(8)])
    def z(Z):
     return (leaf.predict((Z.transpose(1,0,2)@O).transpose(1,0,2)).transpose(1,0,2)@O.transpose(0,2,1)).transpose(1,0,2)
    L=z(B);V=z(X)
    if model=='rfour':
     r=L[:,::2].reshape(len(B),-1);v=V[:,::2].reshape(len(X),-1)
    else:
     L=L.reshape(-1,4,2,d).mean(2);V=V.reshape(-1,4,2,d).mean(2)
     relay=bv.VQ(L.reshape(-1,d),B.reshape(-1,2,d).mean(1)*lam/(lam+.5),rng);mem+=relay.size()
     r=relay.predict(L).reshape(len(B),-1);v=relay.predict(V).reshape(len(X),-1)
   C=bv.fit(r,B.mean(1)*lam/(lam+.125));test=v@C;mem+=C.nbytes
   train=r@C;y=np.zeros_like(Y)
   for k in range(1,5):
    q=bv.VQ(train,None,rng);mem+=q.size()
    train=train-q.predict(train);y+=q.predict(test-y)
    save(model,y,k,perf_counter()-start,mem)
put('weak'+str(sh),rows)
