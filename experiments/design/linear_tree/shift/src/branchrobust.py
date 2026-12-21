from branchwindows import *
sh,n=map(int,sys.argv[1:]);rows=[]
for r in range(sh,40,n):
 rng=np.random.default_rng(12477+r);gs=[2]*4
 l=np.sort(np.exp(rng.normal(0,1.3,8)))[::-1]
 def perturb(d):
  Q=np.linalg.qr(rng.normal(size=(d,d)))[0]
  return (Q*np.linspace(-1,1,d))@Q.T
 P=perturb(8);D=perturb(64);W=np.diag(l**.5)
 for delta in [.02,.10,.25,.45]:
  a=1-delta;b=1+delta
  ref,_=basis_model(l*b/a,gs);upper=a*np.fromstring(ref['oracle_up'],sep=' ')
  for method,t,c in [('nominal',1.,1.),('safe',a,b)]:
   info,S=basis_model(l*t/c,gs);x=S[0][1]
   M,U,p,q,h,f=codec(l*t/c,gs,x)
   lower=float(info['lower'])*(a**2/b if method=='safe' else max(0,2*a-b))*a/b**2
   for name,K,V in [('random',W@(np.eye(8)+delta*P)@W,np.eye(64)+delta*D),('corner',a*np.diag(l),b*np.eye(64))]:
    gains=[]
    for k in range(1,5):
     L=np.zeros((8,64));L[:k]=np.hstack([(f[:k]*m[:k])[:,None]*m[None,:]for m in M.T])
     A=L.reshape(8,8,8).sum(1)
     gain=np.trace(K-(np.eye(8)-A)@K@(np.eye(8)-A).T-L@V@L.T)
     gains.append(gain/upper[k-1])
    if method=='safe' or 2*a>=b:assert min(gains)+1e-6>=lower
    rows.append(dict(rep=r,delta=delta,method=method,setting=name,lower=lower if method=='safe' or 2*a>=b else np.nan,ratio=min(gains)))
put('robust'+str(sh),rows)
