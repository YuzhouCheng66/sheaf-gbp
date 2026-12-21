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
  a0=a
  Yt=B.mean(1)*lam/(lam+.125)
  for rank in range(5):
   if rank:
    z=np.zeros(4);z[:rank]=8/rank
   else:z=x.copy()
   M,U,s,c,h,f=codec(l,gs,z);s*=31.75;c*=31.75;h*=31.75
   f[z<1e-12]=0
   name=['robust','common','two','three','axes'][rank]
   top=None
   for a in [a0,.7,1.,1.25,1.5,1.75,2.,2.25,2.5,3.]:
    v=signals(B)[1];score=[];Cs=[]
    for k in range(1,5):
     C=np.linalg.pinv(v[:,:k])@Yt;Cs.append(C)
     p=v[:,:k]@C
     score.append(((2*Yt-p)*p).sum(1).mean()/ref[k-1])
    if a==a0:
     w=signals(X)[1]
     for k in range(1,5):
      p=np.zeros_like(Y);p[:,:k]=w[:,:k]
      save(name,p,k,0)
      save(name+'-cal',w[:,:k]@Cs[k-1],k,0)
    if top is None or min(score)>top[0]:top=min(score),a,Cs
   _,a,Cs=top;w=signals(X)[1]
   for k in range(1,5):save(name+'-tune',w[:,:k]@Cs[k-1],k,0)
put('allocation'+str(sh),rows)
