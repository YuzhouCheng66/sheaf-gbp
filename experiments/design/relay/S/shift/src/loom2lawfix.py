from loom2flag import *
from loom2probe import panels
from scipy.optimize import minimize
def designs(G,limit=None,B=16,v=4.):
 w,U=eig(G);d=len(w);j=np.arange(d)
 if w[0]<1.e-15:
  for k in range(1,d+1):
   for key in ('known','matched','robust','aligned','uniform','direct'):
    yield k,key,np.zeros((d,d)),np.zeros((d,d)),1.,0.
  return
 w=w/w[0]
 def budget(g):
  g=np.maximum(g,0.)
  return energy(np.ones(d),v,B,g)
 cells=np.tril(np.ones((d,d)))*w
 sols=[budget(g)for g in cells]
 E=np.array([g@(x/(v+x)) for x,g in zip(sols,cells)])
 D=cells/E[:,None]
 def dual(p):
  g=p@D
  x=budget(g);s=D@(x/(v+x))
  return p@s,s,x
 out=minimize(lambda p:dual(p)[0],np.ones(d)/d,jac=lambda p:dual(p)[1],method='SLSQP',
    bounds=[(0.,1.)]*d,constraints=[dict(type='eq',fun=lambda p:p.sum()-1)],options={'ftol':1.e-13,'maxiter':1000})
 p=out.x.clip(min=0);p=p/p.sum()
 hi,s,r=dual(p);lo=s.min();gap=hi-lo
 assert -1.e-8<=gap<1.e-4
 h0,_,_,c=minimax(np.ones(d),v,B)
 m=budget(cells[:limit].mean(0))
 assert lo>=c['alpha']-1.e-5
 for i in j:
  for key,x in [('known',sols[i]),('matched',m),('robust',r),('aligned',h0),('uniform',np.full(d,B/d)),('direct',None)]:
   f=(np.ones(d)if x is None else x/(v+x))*(j<=i)
   F=(U*f)@U.T
   yield i+1,key,F,F-F@F,lo,gap
def score(name,src,tgt,X,Y,n,noise=None,Yn=None,limit=None):
 t=X[:n].T@Y[:n]/n;G=t@t.T
 for k,rule,F,N,alpha,gap in designs(G,limit):
  if limit and k>limit:continue
  A=F@t;pp=X[n:]@A
  err=((pp-Y[n:])**2).sum(1)+np.trace(G@N)
  base=(Y[n:]**2).sum(1)
  if noise is not None:
   err+=np.sum(noise*(A@A.T))+Yn;base+=Yn
  assert np.all(np.isfinite(err))
  yield dict(panel=name,src=src,tgt=tgt,d=X.shape[1],n=len(err),k=k,rule=rule,fitgain=np.trace(F@G),base=base.mean(),mse=err.mean(),alpha=alpha,gap=gap)
def views(f):
 data=prep(f);n=1200
 for j,Z in data.items():
  l,U=eig(Z[:n].T@Z[:n]/n);d=min(16,len(l))
  X=Z@U[:,:d]/np.sqrt(l[:d])
  for g,y in data.items():
   if g==j:continue
   yield from score('views'+str(f),j,g,X,y/np.sqrt(y.shape[1]),n)
def archival():
 for kind in ('prompt','tau'):
  for name,fold,tr,te,yt,yv in panels(kind):
   q=3 if kind=='prompt' else 2
   n,g,m=tr.shape
   correction=(1/q-1/m)
   x=np.vstack((tr.mean(2),te.mean(2)));x-=x[:n].mean(0)
   y=np.vstack((yt,yv));y-=yt.mean(0)
   C=x[:n].T@x[:n]/n+np.diag(tr.var(2,ddof=1).mean(0)*correction)
   l,U=eig(C);keep=l>1.e-10;assert keep.any()
   W=U[:,keep]/np.sqrt(l[keep])
   extra=W.T@np.diag(te.var(2,ddof=1).mean(0)*correction)@W
   yield from score(kind,name,fold,x@W,y/np.sqrt(y.shape[1]),n,extra,(yv*(1-yv)).mean(1),y.shape[1])
if __name__=='__main__':
 f=int(sys.argv[1])
 save('lawfix'+str(f),list(views(f) if f<6 else archival()))
