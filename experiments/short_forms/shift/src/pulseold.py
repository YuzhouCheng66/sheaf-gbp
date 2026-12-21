"""Development controls. Identical nested threshold applied without changes."""
from pulsefixed import *
def run(tag,b):
 X,V,mask=sets[tag];Y=X[b];Z=V[b]
 C,T=np.flatnonzero(mask[b]),np.flatnonzero(~mask[b])
 h=dict(C=C,T=T,I=ids(T),key=np.tile(np.repeat([1.,-1.],5),32),dom=np.zeros(32,int),d=10,k=8)
 M,A,p=getfit(Y,h)
 v,w=tune(Y,h,4)
 F,sec=measure(lambda:train_only(Y,h))
 x=Z[:,p['J']];y=Z[:,p['I']]
 CC=path(p,True)[v];RR=path(p,False)[w]
 a=decomposition(p,x,y,CC,RR)
 G=int(min(F[:2])>.001);v=loss(y,raw(p,CC,x));w=loss(y,raw(p,RR,x))
 u=loss(y,raw(p,projected(p,RR),x))
 assert p['bits']==48 and len(p['J'])==80
 return dict(tag=tag,rep=b,n=64,gate=G,loo=int(loo(p,True)-loo(p,False)>.001),gate_s=sec,queries=strq(A),pred=F[0],extra_pred=F[1],gain=a[0],extra=a[1],observed=a[4],tax=a[5],c=v,r=w,u=u,split=loss(y,raw(p,p['B'],x)))
if __name__=='__main__':
 try:
  sets={}
  for tag,path0,k in [('mg',gc.P/'mg-','Y'),('lm',Path('private/loom/lm-'),'X')]:
   with np.load(str(path0)+'train.npz')as a:Y=a[k].astype(float);m=a['mask']
   with np.load(str(path0)+'test.npz')as a:Z=a[k].astype(float);assert np.array_equal(m,a['mask'])
   sets[tag]=Y.reshape(-1,64,320),Z.reshape(len(Y),-1,320),m
  work=[(tag,b)for tag,(Y,Z,m)in sets.items()for b in range(len(Y))]
  part=[run(*v)for j,v in enumerate(work)if j%c.size==c.rank]
  out=c.gather(part,root=0)
  if not c.rank:save('old',sorted(sum(out,[]),key=lambda a:(a['tag'],a['rep'])))
 except BaseException:traceback.print_exc();c.Abort(1)
