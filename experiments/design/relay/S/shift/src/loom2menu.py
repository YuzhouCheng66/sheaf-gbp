"""Rank-dependent finite sampling design, with out-of-fold spectral calibration."""
from loom2core import *
from functools import lru_cache
@lru_cache(None)
def integer(g,b,d,u):
 def emit(g,b):
  if g==1:
   if 0<=b<=d and b%u==0:yield [b]
   return
  for a in range(0,min(d,b)+1,u):
   if b-a>(g-1)*d:continue
   for t in emit(g-1,b-a):yield [a]+t
 return np.asarray(list(emit(g,b)),dtype=np.int16)
def curves(model,N):
 V=[]
 for n in np.array_split(N,max(1,int(np.ceil(len(N)/512)))):
  mask=(n>0).astype(float);Z=model.K*mask[:,:,None]*mask[:,None,:]
  p=np.arange(n.shape[1]);Z[:,p,p]+=np.where(mask,model.w*(1./np.maximum(n,1)-1/model.d)+model.rho,1)
  C=model.C*mask[:,:,None]
  W=np.linalg.solve(Z,C)
  V.append(np.linalg.eigvalsh(C.transpose(0,2,1)@W)[:,::-1].clip(min=0).cumsum(axis=1)/model.m)
 return np.concatenate(V)
def explore(kind,model,seed,ks):
 g,d=model.g,model.d
 wide,half=candidates(kind,g,seed)
 if kind=='six':
  seedn=np.array([wide]+half)
  seedv=curves(model,seedn)
  ns=[seedn];vs=[seedv]
  for k in ks:
   j=seedv[:,k-1].argmax()
   n=seedn[j];val=seedv[j,k-1]
   for step in range(12):
    a,b=np.where((n[:,None]>0)&(n[None,:]<d)&~np.eye(g,dtype=bool))
    N=np.tile(n,(len(a),1));I=np.arange(len(a))
    N[I,a]-=1;N[I,b]+=1
    V=curves(model,N);j=V[:,k-1].argmax()
    ns.append(N);vs.append(V)
    if V[j,k-1]<=val+1.e-10:break
    n=N[j];val=V[j,k-1]
  N=np.vstack(ns);V=np.vstack(vs)
 else:
  N=integer(g,int(wide.sum()),d,3 if kind=='prompt' else 1)
  V=curves(model,N)
 order=[V[:,k-1].argmax()for k in ks]
 scale=3 if kind=='prompt' else 1;neym=np.full(g,scale)
 while neym.sum()<wide.sum():
  j=np.where(neym+scale<=d,model.w/(neym*(neym+scale)),-1).argmax();neym[j]+=scale
 plans={}
 for k,i in zip(ks,order):
  plans[k]=dict(wide=wide,optimal=N[i],reuse=N[order[-1]],oneplan=N[order[0]],neyman=neym)
  assert abs(model.fit(N[i],k)[2]-V[i,k-1])<1.e-8
  assert np.all(N[i]<=d)and N[i].sum()==wide.sum()
 return plans,len(N)
def moments(X,Y,model,n,A,B):
 i=np.flatnonzero(n);q=Y.shape[1]
 z=(X[:,i].mean(-1)-model.x[i])@A[i]
 var=X[:,i].var(-1,ddof=1)@((1/n[i]-1/model.d)[:,None]*A[i]**2)
 a=np.mean(z*((Y-model.y)@B.T),axis=0)/q
 b=np.mean(z*z+var,axis=0)*np.sum(B*B,axis=1)/q
 return a,b
def prepare(kind,unit,fold,tr,yt):
 seed=47101+sum((i+1)*ord(c)for i,c in enumerate(kind+'$'+unit+'#'+fold))
 n,g,d=tr.shape;kmax=min(g,yt.shape[1]);ks=sorted(set([1,2,kmax]))
 splits=np.random.default_rng(seed+412).permutation(n)%4
 z={};start=clock()
 for j in range(4):
  mask=splits!=j
  M=Model(tr[mask],yt[mask]);plans,_=explore(kind,M,seed,ks)
  for k in ks:
   for label in ['wide','optimal','reuse']:
    counts=plans[k][label];A,B,_=M.fit(counts,k)
    a,b=moments(tr[~mask],yt[~mask],M,counts,A,B)
    if (k,label)not in z:z[k,label]=np.zeros((2,k))
    z[k,label][:,:len(a)]+=np.stack((a,b))*sum(~mask)/n
 cv=clock()-start;start=clock()
 model=Model(tr,yt)
 plans,menu=explore(kind,model,seed,ks);ft=clock()-start
 return model,plans,z,seed,menu,ft,cv
def run(kind,unit,fold,tr,te,yt,yv):
 M,plans,z,seed,menu,ft,cv=prepare(kind,unit,fold,tr,yt)
 rows=[];pair=[];components=[];saved={}
 cs=samples(te,seed+88,24)
 for k,plan in plans.items():
  for name,n in plan.items():
   t=clock();A,B,V=M.fit(n,k);fit=clock()-t
   sizes=dict(kind=kind,unit=unit,fold=fold,k=k,plan=name,counts=vstr(n),cap=M.d,q=int(n.sum()),active=int((n>0).sum()),menu=menu,
       target=M.m,ntrain=len(tr),rows=len(te),search_ms=ft*1000,xfit_ms=cv*1000,final_ms=fit*1000,score=V)
   dec={'raw':np.ones(len(B))}
   if (k,name)in z:
    a,b=z[k,name][:,:len(B)]
    dec['soft']=np.clip(a/np.maximum(b,1.e-13),0,1)
    dec['hard']=((2*a-b)>0).astype(float)
    dec['prefix']=(np.arange(len(B))<np.argmax(np.r_[0,(2*a-b).cumsum()])).astype(float)
    dec['scalar']=np.full(len(B),np.clip(a.sum()/max(1.e-13,b.sum()),0,1))
    if k==max(plans):
     ae,be=moments(te,yv,M,n,A,B)
     for l in range(len(B)):
      components.append(dict(kind=kind,unit=unit,fold=fold,plan=name,mode=l+1,rows=len(te),align=a[l],energy=b[l],pred=2*a[l]-b[l],real=2*ae[l]-be[l],test_align=ae[l],test_energy=be[l],alpha=dec['soft'][l],train=(B[l]@B[l])/M.m))
   for method,alpha in dec.items():
    used=(alpha>1.e-14)&(np.linalg.norm(B,axis=1)>1.e-12)
    AA=A[:,used];BB=alpha[used,None]*B[used]
    F=AA@BB;b0=M.y-M.x@F
    loss=exact(te,yv,n,F,b0)
    (mc,clip),x=replay(cs,n,M,AA,BB,yv)
    us,size=timed(x,M,n,AA,BB)
    rows.append(dict(**sizes,rule=method,used=int(used.sum()),mse=loss.mean(),clip=clip.mean(),mc=mc.mean(),us=us,size=size,
        pred=np.sum(2*alpha*a-alpha**2*b)if (k,name)in z else ''))
    saved[k,name,method]=loss,clip
    if k==max(plans) and (k,name)in z and method=='raw':
     l0=np.mean((yv-M.y)**2+yv*(1-yv))
     assert abs(l0-loss.mean()-(2*ae-be).sum())<1.e-9
  def score(p,t='raw',l=0):return saved[k,p,t][l]
  data=dict(vsreuse=score('reuse')-score('optimal'),vswide=score('wide')-score('optimal'),
   vsneyman=score('neyman')-score('optimal'),vsoneplan=score('oneplan')-score('optimal'),
   softwide=score('wide')-score('wide','soft'),softopt=score('optimal')-score('optimal','soft'),
   joint=score('wide')-score('optimal','soft'),jointclip=score('wide','raw',1)-score('optimal','soft',1),
   softvsscalar=score('wide','scalar')-score('wide','soft'),softvsprefix=score('wide','prefix')-score('wide','soft'),
   softvs1=saved[1,'wide','raw'][0]-score('wide','soft'))
  for j in range(len(yv)if kind=='tau'else 1):
   pair.append(dict(kind=kind,unit=unit,fold=fold,k=k,row=j,**{key:(x[j]if kind=='tau'else x.mean())for key,x in data.items()}))
 return rows,pair,components
if __name__=='__main__':
 ix,size=map(int,sys.argv[1:]);a=[];b=[];c=[]
 for num,args in enumerate(cases(ix,size)):
  x,y,z=run(*args);a+=x;b+=y;c+=z
  if num%5==0 or args[0]=='six':print(ix,args[:3],len(a),flush=True)
 save('menu'+str(ix),a);save('compare'+str(ix),b);save('modes'+str(ix),c)
