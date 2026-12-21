"""Prospective rank forecasts. No access to evaluation data in plan selection."""
from loom2menu import *
from loom2fresh import fresh

def scored(M,N,te,yv):
 start=clock()
 mask=(N>0).astype(float)
 Z=M.K*mask[:,:,None]*mask[:,None,:];p=np.arange(M.g)
 factor=np.where(mask,1./np.maximum(N,1)-1/M.d,0)
 Z[:,p,p]+=np.where(mask,M.w*factor+M.rho,1)
 C=M.C*mask[:,:,None];W=np.linalg.solve(Z,C)
 e,V=np.linalg.eigh(C.transpose(0,2,1)@W);V=V[:,:,::-1]
 tr=e[:,::-1].clip(min=0).cumsum(1)/M.m
 dt=clock()-start
 x=te.mean(-1)-M.x;y=yv-M.y
 var=te.var(-1,ddof=1).mean(0)
 A=(x.T@x/len(x))@W+(var*factor)[:,:,None]*W
 D=V.transpose(0,2,1)@(W.transpose(0,2,1)@(2*x.T@y/len(x)-A))@V
 gain=np.diagonal(D,axis1=1,axis2=2).cumsum(1)/M.m
 base=np.mean(y*y+yv*(1-yv))
 for ix in {tr[:,0].argmax(),tr[:,-1].argmax(),tr[:,[0,-1]].mean(1).argmax()}:
  for k in [1,M.m]:
   a,b,v=M.fit(N[ix],k);pred=a@b
   assert abs(v-tr[ix,k-1])<1.e-8
   loss=exact(te,yv,N[ix],pred,M.y-M.x@pred)
   assert abs(loss.mean()+gain[ix,k-1]-base)<2.e-8,(ix,k,loss.mean(),base,gain[ix,k-1])
 return tr,base-gain,base,dt

def side(T,R,eps=0):
 t=T[:,[0,-1]];r=R[:,[0,-1]]
 law=np.array([[1-eps,eps],[eps,1-eps]])
 ids=(t@law).argmax(0)
 def risk(err):
  return ((1-err)*(r[ids[0],0]+r[ids[1],1])+err*(r[ids[0],1]+r[ids[1],0]))/2
 return ids,risk

def code(T,R,m):
 # Best ordinal partition restricted to contiguous intervals.
 d=T.shape[1];h=T.cumsum(1);h=np.column_stack((np.zeros(len(T)),h))
 cache={}
 for a in range(d):
  for b in range(a+1,d+1):
   v=h[:,b]-h[:,a];j=int(v.argmax());cache[a,b]=v[j],j
 best=(-1,None,None)
 for cuts in itertools.combinations(range(1,d),m-1):
  z=(0,)+cuts+(d,)
  a=0;choices=[]
  for l,u in zip(z,z[1:]):
   v,j=cache[l,u];a+=v;choices.extend([j]*(u-l))
  if a>best[0]:best=(a,cuts,choices)
 return best[0]/d,np.mean(R[best[2],np.arange(d)]),vstr(best[1])
def profile(kind,unit,fold,tr,te,yt,yv,bonus=0,reg=.1,correct=True):
 M=Model(tr,yt,reg,correct);g=M.g;B=g*(3 if kind=='prompt' else 2)+bonus
 if kind=='six':
  wide,focus=candidates(kind,g,89465+int(unit))
  init=np.array([wide]+focus);v=curves(M,init);pool=[init]
  for w in [0.,.5,1.]:
   f=lambda z:z[:,0]*w+z[:,-1]*(1-w)
   i=f(v).argmax();n=init[i];cur=f(v)[i]
   for j in range(12):
    a,b=np.where((n[:,None]>0)&(n[None,:]<M.d)&~np.eye(g,dtype=bool))
    N=np.tile(n,(len(a),1));ix=np.arange(len(N));N[ix,a]-=1;N[ix,b]+=1
    vals=f(curves(M,N));i=vals.argmax();pool.append(N)
    if vals[i]<=cur+1.e-10:break
    cur=vals[i];n=N[i]
  N=np.unique(np.vstack(pool),axis=0)
 else:N=integer(g,B,M.d,3 if kind=='prompt' else 1)
 T,R,base,dt=scored(M,N,te,yv)
 assert T.shape[1]==min(g,M.m) and np.all(N.sum(1)==B)
 t=T[:,[0,-1]];r=R[:,[0,-1]]
 (i,j),ev=side(T,R);(l,_),lv=side(T,R,.5)
 hi=r.mean(1).argmin()
 row=dict(kind=kind,unit=unit,fold=fold,g=g,d=M.d,m=M.m,budget=B,bonus=bonus,n=len(tr),nt=len(te),menu=len(N),reg=reg,correct=int(correct),
  ms=dt*1.e3,base=base,early=ev(0),late=lv(.5),oracle=r[hi].mean(),low=r[i].mean(),high=r[j].mean(),
  tr_early=t.max(0).mean(),tr_late=t[l].mean(),count1=vstr(N[i]),countd=vstr(N[j]),countfix=vstr(N[l]),countpost=vstr(N[hi]),
  early1=r[i,0],earlyd=r[j,1],late1=r[l,0],lated=r[l,1],switch=int(i!=j),trainratio=t.max(0).mean()/max(t[l].mean(),1.e-15))
 if not bonus:
  full=np.flatnonzero((N==B//g).all(1))[0]
  row.update(equal=r[full].mean(),equal1=r[full,0],equald=r[full,1])
  for e in [10,25,50]:
   _,fn=side(T,R,e/100)
   row['err'+str(e)]=fn(e/100);row['blind'+str(e)]=ev(e/100)
  assert abs(row['err50']-row['late'])<1.e-12
 if kind in ['five','interest'] and not bonus and len(tr)==512:
  for m in [1,2,3,g]:
   tv,rv,codes=code(T,R,m)
   row['uniform'+str(m if m<g else 9)]=rv;row['tc'+str(m if m<g else 9)]=tv;row['cut'+str(m if m<g else 9)]=codes
  n=np.ones(g,dtype=int)
  while n.sum()<B:
   h=np.where(n<M.d,M.w/(n*(n+1)),-1).argmax();n[h]+=1
  row['neyman']=r[np.flatnonzero((N==n).all(1))[0]].mean()
  U=curves(Model(te,yv,reg=0.),N)[:,[0,-1]]
  vy=np.mean((yv-yv.mean(0))**2+yv*(1-yv))
  row['refitpost']=vy-U.mean(1).max();row['refitearly']=vy-U.max(0).mean()
 return row
if __name__=='__main__':
 ix,size=map(int,sys.argv[1:]);a=[]
 for kind,unit,fold,tr,te,yt,yv in fresh(ix,size):
  for n in [32,64,128,256,512]:
   for b in ([0,1,2]if n==512 else [0]):
    a.append(profile(kind,unit,fold,tr[:n],te,yt[:n],yv,b))
  print(ix,kind,unit,len(a),flush=True)
 save('price'+str(ix),a)
