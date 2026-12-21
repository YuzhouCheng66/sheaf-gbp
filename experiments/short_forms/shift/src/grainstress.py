"""Exploratory memory-matched low-rank readouts, corrected PMF and Fisher CAT."""
from graincore import *
import glassactive as pm
import portclassic as cl
from numpy.polynomial.hermite import hermgauss
def fisher(Z,J,I,w,p,info):
 wt=np.tile(w,(len(Z),1));idx=np.arange(len(Z))
 free=np.ones((len(Z),len(J)),bool);steps=[]
 for i in range(80):
  j=np.where(free,wt@info,-np.inf).argmax(1);free[idx,j]=False
  a=J[j];steps.append(a);prob=p[:,a].T
  wt*=np.where(Z[idx,a,None],prob,1.-prob);wt/=wt.sum(1,keepdims=True)
 return wt@p[:,I],np.stack(steps,1)
def run(z):
 if z['mode']!='main':return []
 Y,h,l=sample(z);Z,_,_=sample(z,'test');I=h['I'];C=h['C'];T=h['T'];key=h['key'];b=int(z['rep']);K=key[I]
 F=next(w for w in table('train')if w['tag']==z['tag']and w['idx']==z['idx'])
 (M,A,p),ft=measure(lambda:getfit(Y,h),3);J=p['J'];assert strq(A)==F['queries']
 y=Z[:,I];x=np.ascontiguousarray(Z[:,J]);out=[]
 def add(m,fn,secs,size,error=0.,rounds=1):
  U=Z if rounds>1 else x
  (V,j),bat=measure(lambda:fn(U),3 if rounds>1 else 11)
  (Q,r),sg=measure(lambda:fn(U[:1]),5 if rounds>1 else 25)
  assert V.shape==y.shape and np.isfinite(V).all()and abs(V[:1]-Q).max()<1.e-7 and j.shape[-1]==80
  assert V.min()>=0. and V.max()<=1. and np.isin(j,ids(C)).all()and all(len(set(v))==80 for v in np.atleast_2d(j))
  e=V-y;out.append(dict(**base(z),method=m,brier=np.mean(e*e),mae=np.abs(e@K/160.).mean(),cache=size,off_s=secs,single_s=sg,batch_s=bat,prompt_bytes=l[j].sum(-1).mean(),rounds=rounds,tail=error))
 def ridge():
  loss0=[]
  for v in np.array_split(np.arange(len(Y)),4):
   _,_,q=getfit(np.delete(Y,v,axis=0),h)
   loss0.append(loss(Y[v][:,I],raw(q,path(q,False),Y[v][:,q['J']])))
  ix=np.mean(loss0,axis=0).argmin()
  assert ix==int(F['r'])
  return path(p,False)[ix]
 W,d=measure(ridge);d+=ft
 a=p['mu']-p['m']@W
 add('raw',lambda x:((x@W+a).clip(0,1),J),d,W.nbytes+a.nbytes)
 for kind in ('slope','train'):
  def sv():
   mat=np.eye(80)if kind=='slope'else np.linalg.cholesky(p['F'].T@p['F']/len(Y)+np.eye(80)*.01).T
   u,s,v=np.linalg.svd(mat@W,full_matrices=False)
   return np.linalg.solve(mat,u)*s,v,s
  (u,v,s),t=measure(sv,3)
  for k in [8,10,16]:
   B=u[:,:k].copy();D=v[:k].copy();a=p['mu']-(p['m']@B)@D
   add(kind+str(k),lambda x:(((x@B)@D+a).clip(0,1),J),d+t,B.nbytes+D.nbytes+a.nbytes,np.sum(s[k:]**2)/160)
 cache,t=measure(lambda:pm.prepare(pm.fit(Y.reshape(-1,32,10),C,T,b),A,T,False))
 size=sum(v.nbytes for v in cache)
 add('pmfsame',lambda x:(pm.predict(x,cache),J),t+ft,size)
 def lin():
  v=(Y[:,J]-.5)@key[J]/80;u=(Y[:,I]-.5)@K/160
  x=v-v.mean();m=x@u/max(x@x,1.e-14)
  return m,u.mean()-m*v.mean()
 (m,q),tt=measure(lin,3)
 def correct(x):
  v=pm.predict(x,cache)
  g=((x-.5)@key[J]/80*m+q).clip(-.5,.5)
  return (v+(g-(v-.5)@K/160)[:,None]*K).clip(0,1),J
 add('pmfcal',correct,t+ft+tt,size+16)
 cl.G=1;cl._width=lambda n:n
 def irt():
  p,w,_=cl.irt(Y,key)
  theta=hermgauss(25)[0]*np.sqrt(2.)
  a=np.log(p[12:14]/(1.-p[12:14]));d=(a[1]-a[0])/(theta[13]-theta[12])
  U=ids(C);V=p[:,U]
  return p,w,V*(1-V)*d[U]**2
 (f,w,H),ft=measure(irt)
 add('fisher',lambda X:fisher(X,ids(C),I,w,f,H),ft,f.nbytes+w.nbytes+H.nbytes,rounds=80)
 return out
if __name__=='__main__':collect('stress',run)
