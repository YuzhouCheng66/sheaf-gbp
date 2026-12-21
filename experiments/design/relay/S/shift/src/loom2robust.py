"""Finite menus: unrestricted preview codes, a robust design, and serialization."""
from loom2price import *
from scipy.optimize import linprog

def partitions(n,m):
 def rec(prefix,t):
  if len(prefix)==n:
   if t==m:yield prefix
   return
  for j in range(min(m,t+1)):
   yield from rec(prefix+[j],max(t,j+1))
 yield from rec([],0)
def unrestricted(T,R,m):
 d=T.shape[1];cache={};best=(-1,None,None)
 for labels in partitions(d,m):
  acts=np.empty(d,int);val=0
  for j in range(m):
   sub=tuple(i for i,u in enumerate(labels)if u==j)
   if sub not in cache:
    t=T[:,sub].sum(1);a=t.argmax();cache[sub]=a,t[a]
   a,v=cache[sub];val+=v
   acts[list(sub)]=a
  if val>best[0]+1e-14:best=(val,acts,labels)
 return best[0]/d,R[best[1],np.arange(d)].mean(),vstr(best[2])
def robust(T,L):
 V=T.max(0);n=len(T);d=T.shape[1]
 Z=T/V
 # minimax over unknown rank law (dual)
 r=linprog(c=np.r_[np.zeros(d),1],A_ub=np.column_stack((Z,-np.ones(n))),b_ub=np.zeros(n),
     A_eq=[np.r_[np.ones(d),0]],b_eq=[1],bounds=(0,None),method='highs')
 assert r.success
 p=-r.ineqlin.marginals
 assert abs(p.sum()-1)<2.e-6 and np.min(p@Z)>r.fun-2.e-6
 # Upper hull, using zero as origin
 H=[0];y=np.r_[0,V]
 for i in range(1,d+1):
  while len(H)>1 and (y[i]-y[H[-1]])*(H[-1]-H[-2])>=(y[H[-1]]-y[H[-2]])*(i-H[-1]):H.pop()
  H.append(i)
 h=np.array(H);s=np.diff(y[h])/np.diff(h);j=h[1:]-1
 w=(s-np.r_[s[1:],0])*(j+1)/V[j]
 ids=T.argmax(0)[j];q=w/w.sum()
 fit=np.min(q@Z[ids])
 assert fit>=1/w.sum()-1.e-9 and r.fun+2.e-6>fit
 return dict(factor=w.sum(),hull=fit,LP=r.fun,static=np.max(Z.min(1)),equal=Z[T.mean(1).argmax()].min(),
    hull_mse=(q@L[ids]).mean(),lp_mse=(p@L).mean(),kappa=1+np.tanh(np.diff(np.log(np.arange(1,d+1)))/4).sum())
def digital(M,n,k,cs,yv):
 a,b,_=M.fit(n,k)
 i=np.where(n>0)[0]
 a=a[i];l=len(b);v=yv*(1-yv)
 counts=cs[:,:,i,n[i]-1]
 x=counts/n[i];z=(x-M.x[i])@a
 # mixed radix coding. Inputs, counts and dictionary shared in advance.
 radix=np.cumprod(np.r_[1,(n[i]+1)[:-1]]);w=(counts@radix).astype('int64')
 unpack=(w[:,:,None]//radix)%(n[i]+1)
 assert np.max(abs(unpack-counts))==0
 def risk(z,clip=False):
  p=z@b+M.y
  if clip:p=p.clip(0,1)
  return ((p-yv)**2+v).mean()
 r=dict(raw=risk(z),clip=risk(z,True),bits32=32*l,pack=np.ceil(np.log2(np.prod(n[i]+1))),
  coord=np.ceil(np.log2(n[i]+1)).sum(),fp16=risk(z.astype('float16').astype(float)),slots=l,active=len(i))
 # Fixed scale bounds for every feasible binary group count. No test-based scaler.
 lo=np.minimum(a,0).sum(0)-M.x[i]@a
 hi=np.maximum(a,0).sum(0)-M.x[i]@a
 for bits in (2,4,8):
  s=(hi-lo)/(2**bits-1)
  code=np.rint((z-lo)/s)
  assert code.min()>=0 and code.max()<=2**bits-1
  r['q'+str(bits)]=risk(code*s+lo)
 return r
if __name__=='__main__':
 ix,size=map(int,sys.argv[1:]);rows=[];bits=[];regs=[]
 for kind,u,f,tr,te,yt,yv in fresh(ix,size):
  M=Model(tr,yt);N=integer(M.g,2*M.g,M.d,1);spec=dict(kind=kind,unit=u)
  T,L,_,_=scored(M,N,te,yv)
  row={**spec,**robust(T,L)}
  for m in [2,3]:
   a,b,_=code(T,L,m);c,d,p=unrestricted(T,L,m)
   assert c>=a-1.e-12
   row.update({f'unrestricted{m}':d,f'labels{m}':p,f'trainadv{m}':c-a,f'testadv{m}':b-d})
  rows.append(row)
  cs=samples(te,147654+int(u)+M.g*512,24)
  j=T[:,[0,-1]].sum(1).argmax()
  for k in [1,M.m]:
   for key,l in [('early',T[:,k-1].argmax()),('late',j)]:
    bits.append(dict(**spec,policy=key,k=k,mse=L[l,k-1],**digital(M,N[l],k,cs,yv)))
  for reg,corr in [(0.,True),(.01,True),(.1,True),(1.,True),(.1,False)]:
   model=Model(tr,yt,reg,corr)
   t,r,_,_=scored(model,N,te,yv)
   (a,b),ev=side(t,r);(l,_),lv=side(t,r,.5)
   regs.append(dict(**spec,ridge=reg,correction=int(corr),early=ev(0),late=lv(.5),diff=lv(.5)-ev(0),oracle=r[:,[0,-1]].mean(1).min(),disagree=int(a!=b)))
 save('rob'+str(ix),rows);save('bits'+str(ix),bits);save('penalty'+str(ix),regs)
