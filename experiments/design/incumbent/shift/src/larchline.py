from irisbase import *
import ctypes as ct,os
def save(tag,rows):
 with (O/('larch-'+tag+'.csv')).open('x')as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
@lru_cache(None)
def binary():
 lib=ct.CDLL(os.environ['LINE_SO'])
 line=lib.line
 V=np.ctypeslib.ndpointer(dtype=np.float64,flags="C_CONTIGUOUS")
 Y=np.ctypeslib.ndpointer(dtype=np.int32,flags="C_CONTIGUOUS")
 line.argtypes=[V,ct.c_int,ct.c_int,Y,ct.c_int,V,V,V,ct.c_double,ct.c_int,ct.c_double,V]
 line.restype=ct.c_double
 return line
def draw2(p,U,x,I):
 j=np.searchsorted(np.r_[np.cumsum(p)[:-1],1.],U)
 a=x[np.arange(len(x))[:,None],I[j]]
 return j,(a[:,0]-a[:,1])**2,a.mean(1)
def propose(x,d,u,I,method='mean'):
 m=len(d);n=x.shape[1]
 j,r,y=draw2(d,u,x,I)
 count=np.bincount(j,minlength=m);total=np.bincount(j,weights=r,minlength=m)
 est=(total+8*r.mean())/(count+8)
 q=assign(np.where(d>0,-est,np.inf),n)
 return q,y
def tangent(d,q):
 active=q>0
 w=np.min(d[active]/q[active])
 if w>1-1.e-9:return d.copy(),.5
 assert w>0
 b=(d-w*q)/(1-w)
 assert b.min()>-1.e-14
 return np.maximum(b,0),w
def runner(x,plus,minus,w,U,mode,rate):
 N,n=x.shape;I=sets(n);z=np.empty((N,5))
 sec=binary()(x,N,n,I.astype(np.int32),len(I),plus,minus,U,w,mode,rate,z)
 assert sec>=0
 return z,sec
def reference(X,d):
 I=sets(X.shape[1]);R=((X[:,I].mean(2)-X.mean(1)[:,None])**2)
 c=R.mean(0);n=X.shape[1]
 return R,dict(uniform=c.mean(),base=c@d,face=c@assign(np.where(d>0,c,np.inf),n),allopt=c@assign(c,n))
def legal(X,d):
 I=sets(X.shape[1])
 return max(abs(d@incidence(I)-2/X.shape[1]).max(),abs(d.sum()-1),-d.min())
def trial(X,d,law,tape,seed,methods,metaid,fit=None):
 N,n=X.shape;I=sets(n);m=len(I);H=min(1024,N//4)if fit is None else fit
 gen=np.random.default_rng(seed)
 idx=(gen.integers(0,N,N)if law=='iid'else gen.permutation(N)if law=='shuffle'else np.arange(N))
 x=np.ascontiguousarray(X[idx],dtype=float)
 U=gen.uniform(size=(N,3));obs=x[:H]
 start=perf_counter();q,y=propose(obs,d,U[:H,0],I);b,w=tangent(d,q)
 setup=perf_counter()-start;B=x[H:]
 # save the actual trajectories before looking at counterfactual costs
 records=[(mtd,runner(B,q,b,win,U[H:],typeid,eta))for mtd,typeid,eta,win in methods(w)]
 R,ref=reference(X,d);C=R[idx];mean=X.mean(1)[idx];Y=C@d;delta=-4*(C[H:]@(q-b))
 delta0=-4*(R.mean(0)@(q-b));yy=(y-mean[:H])**2;hh=N-H
 future=delta[::-1].cumsum()[::-1]/np.arange(hh,0,-1)
 var=np.maximum(0.,(delta[::-1]**2).cumsum()[::-1]/np.arange(hh,0,-1)-future**2)
 common=dict(**metaid,stream=law,draw=tape,N=N,H=H,**ref,observedBase=Y.mean(),start=w,delta=delta0,conditional=delta.mean(),sd=delta.std(),prep=setup,error=max(legal(X,v)for v in (d,q,b)),ratio=(q>0).sum())
 out=[]
 for name,(z,sec) in records:
  W=z[:,0];A=z[:,2];ix=z[:,4].astype(int)
  assert np.all(d[ix]>0) and np.max(abs(z[:,1]-B[np.arange(hh)[:,None],I[ix]].mean(1)))<1e-10
  gain=(W-w)@delta/(4*N);popgain=(W-w).sum()*delta0/(4*N)
  inc=z[:,2]
  predicted=(delta0**2)*(inc@np.arange(hh-1,-1,-1))/(4*N)
  perm=(inc@(np.arange(hh-1,-1,-1)*future**2-var))/(4*N)
  # Last variance is zero. A fixed initial departure is outside the drift identity.
  pop=ref['base']-popgain;real=Y.mean()-gain
  assert real>=-1e-9 and pop>=-1e-9
  out.append(dict(**common,method=name,risk=pop if law=='iid'else real,real=real,mc=(yy.sum()+((z[:,1]-mean[H:])**2).sum())/N,pop=pop,gain=popgain if law=='iid'else gain,drift=predicted if law=='iid'else perm,sec=sec,weight=W.mean(),last=W[-1],early=(W[:512]-w)@delta[:512]/(4*(H+min(hh,512))),floor=abs(W-w).max()))
 return out
def methods(w):
 return [('posterior',0,.5,w),('small',0,.1,w),('large',0,1.,w),('decay',2,.5,w),('latent',1,.5,w),('frozen',0,0.,1.),('half',0,0.,.5+.5*w)]
def run(j):
 name,x=restore(j);d=meta(12,2,name['law']);out=[]
 for law in ['fixed','shuffle','iid']:
  for tape in range(24):
   out.extend(trial(x,d,law,tape,992889+j*100+tape,methods,name))
 print('OK',j,flush=True);return out
if __name__=='__main__':
 i,n=map(int,sys.argv[1:]);save('line'+str(i),[r for j in range(i,72,n)for r in run(j)])
