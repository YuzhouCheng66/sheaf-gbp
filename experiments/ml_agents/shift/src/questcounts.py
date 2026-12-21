"""Independent-template model, fixed balanced probes and locked second study."""
from questcore import *
from questscore import pmf,two,calibration,cv,softmax,logit,expit,linfit
from numpy.polynomial.hermite import hermgauss

def countdesign(A,b,h,N=32):
 S=(A-np.diag(b))/8
 C=h['C'];T=h['T'];count=np.zeros(len(C),int);q=[]
 for i in range(N):
  delta=(sub(S,C,T)**2).sum(1)/(S[C,C]+b[C]).clip(1.e-14)
  j=np.where(count<8,delta,-np.inf).argmax();g=C[j]
  q.append(8*g+(j+count[j])%8);count[j]+=1
  v=S[:,g];denom=S[g,g]+b[g];assert denom>0
  S-=np.outer(v,v)/denom
 return np.array(q)
def countfit(A,b,J,T,mu):
 g,ix,m=np.unique(J//8,return_inverse=True,return_counts=True);ix=ix.reshape(-1)
 L=sub(A,g,g)/8+np.diag(b[g]*(1./m-1./8))
 S=sub(A,g,T)/8
 W=np.linalg.solve(L,S)/m[:,None]
 E=np.eye(len(g))[ix]
 bias=mu[ids(T,8)].reshape(len(T),8)-(mu[J]@E@W)[:,None]
 def predict(x):
  return (bias+(x@E@W)[:,:,None]).reshape(len(x),-1)
 return predict,W.nbytes+bias.nbytes,int(np.ceil(np.log2(m+1)).sum()),W,E
def fit1pl(Y):
 # Match marginal success rates under fixed N(0,1) ability, unit slope.
 a,w=hermgauss(25);w/=np.sqrt(np.pi);u=mean(Y);b=logit(u)
 for _ in range(10):
  p=expit(np.sqrt(2.)*a[:,None]+b)
  b+=(u-w@p)/(w@(p*(1-p))).clip(1.e-10)
 assert abs(u-w@p).max()<1.e-8
 return p,w
def irtread(p,w,Q,I):
 z=p[:,Q].clip(1.e-12,1.-1.e-12);V=p[:,I].copy()
 H=logit(z).T.copy();a=np.log(w)+np.log1p(-z).sum(1)
 return lambda x:softmax(x@H+a,axis=1)@V,H.nbytes+a.nbytes+V.nbytes,len(Q)
def process(z):
 if z['tag']!='llm':return [[]]
 b=int(z['rep']);_,h=sample(z)
 Y=np.load(P/f'next{b}-train.npy').astype(float)
 C=h['C'];T=h['T'];I=h['I'];mu=mean(Y);target=Y[:,I]
 def moment(Y):
  V=np.cov(Y[:,h['J']].T);j=np.arange(64)//8
  cross=V[j[:,None]!=j].mean()
  same=V[(j[:,None]==j)&~np.eye(64,dtype=bool)].mean()
  return cross,same-cross,np.diag(V).mean()-same
 m1=moment(sample(z)[0]);m2=moment(Y)
 def est(Y):
  K=old(Y,h);A,B,_=sectors(Y,h,K)
  return K,A,np.diag(B).copy()
 (K,A,d),ft=measure(lambda:est(Y),3)
 L=joint(A,np.diag(d));S=(A-np.diag(d))/8
 Xt=mu.reshape(15,8)
 e=Xt-Xt.mean(1,keepdims=True)
 var=7*(d-1.e-6)/(len(Y)-1)*(len(Y)/(len(Y)+2))**2
 alpha=(1-var/(e**2).sum(1).clip(1.e-12)).clip(0.,1.)
 correction=((alpha-1)[:,None]*e).ravel()[I]
 rows=[];pending=[]
 samplem=Y.reshape(-1,15,8).mean(2)
 Aemp=8*np.cov(samplem.T,bias=True)+1.e-6*np.eye(15)
 Aoas=8*oas(samplem)[0]+1.e-6*np.eye(15)
 (sync,_,_,_,_,_),tf=measure(lambda:primary(Y,h))
 fac,tm=measure(lambda:pmf(Y,h,b)['L'])
 (M,p,w),ti=measure(lambda:two(Y,h))
 (p1,w1),tr=measure(lambda:fit1pl(Y))
 D,td=measure(lambda:oas(Y)[0]+np.eye(Y.shape[1])*1.e-6)
 a0,ts=measure(lambda:countdesign(A,d,h),3)
 form={'greedy':(a0,ts)}
 for name,H in [('pmffree',fac),('irtfree',M['L']),('synfree',sync),('densefree',D)]:form[name]=measure(lambda:design(H,h,True))
 def add(m,Q,fun,setup=0.,gap=0.,shuffle=False):
  (fn,size,bits),dt=measure(fun,3)
  assert len(set(Q))==len(Q)and set(Q)<=set(h['J'])
  pending.append((m,Q.copy(),fn,size,bits,dt+setup,gap,shuffle))
 def compact(m,Q,A0=A,v=d,setup=ft,center=mu,shuffle=False):
  pred,size,nb,W,E=countfit(A0,v,Q,T,center)
  H=joint(A0,np.diag(v))
  W2,c2=sloped(H,Q,I,center)
  err=max(abs(np.repeat(E@W,8,axis=1)-W2).max(),abs(pred(np.zeros((1,len(Q))))-c2).max())
  assert err<1.e-7
  exact=np.trace(sub(H,I,Q)@W2);g=np.unique(Q//8)
  assert abs(exact-8*np.trace(sub(A0,T,g)/8@(E.T@E)@W))<1.e-7
  add(m,Q,lambda:countfit(A0,v,Q,T,center)[:3],setup,err,shuffle)
 def affine(m,H,Q,setup=0.):
  def mk():
   a,u=sloped(H,Q,I,mu)
   return lambda x:x@a+u,a.nbytes+u.nbytes,len(Q)
  add(m,Q,mk,setup)
 def reg(m,Q):
  g,ix,cnt=np.unique(Q//8,return_inverse=True,return_counts=True)
  E=np.eye(len(g))[ix.reshape(-1)]
  if m.startswith('level'):E=np.ones((len(Q),1))
  x=Y[:,Q]@E
  y=target.reshape(len(Y),-1,8).mean(2)if m.endswith('pool')else target
  V,t=linfit(x,y)if m.startswith('level')else cv(x,y)[:2]
  if m.endswith('pool'):
   u=target.mean(0)-np.repeat(x.mean(0)@V,8)
   fn=lambda z:np.repeat(z@E@V,8,axis=1)+u
  else:
   u=t;fn=lambda z:z@E@V+u
  return fn,V.nbytes+u.nbytes,int(np.ceil(np.log2(E.sum(0)+1)).sum())
 def fact(Q):
  W,u=sloped(fac,Q,I,mu)
  a,z=linfit(Y[:,Q].mean(1,keepdims=True),target.mean(1,keepdims=True))
  def f(x):
   result=(x@W+u).clip(0.,1.);v=(x.mean(1,keepdims=True)@a+z).clip(0.,1.)
   return result+(v-result.mean(1,keepdims=True))
  return f,W.nbytes+u.nbytes+16,len(Q)
 def form0(num):return np.array([8*g+((j+i)%8) for j,g in enumerate(C)for i in range(num)])
 def permute(X,seed):
  # Each model contributes exactly its selected triple after the permutation.
  r=np.random.default_rng(seed);order=np.array([r.permutation(8)for _ in range(len(X))])
  R=X.copy();J=form0(8)
  R[:,J]=X[:,J].reshape(len(X),8,8)[np.arange(len(X))[:,None],order].reshape(len(X),64)
  return R
 for num in [1,2,3,4]:
  Q=form0(num);k=len(Q)
  compact('count',Q);compact('greedy',a0[:k],setup=ft+ts)
  affine('dense_equiv',L,Q,ft)
  for nm in ['level','ridge','levelpool','ridgepool']:add(nm,Q,lambda:reg(nm,Q))
  add('pmf',Q,lambda:fact(Q),tm);add('irt',Q,lambda:irtread(p,w,Q,I),ti)
  add('rasch',Q,lambda:irtread(p1,w1,Q,I),tr)
  if num==1:
   prior=target.mean(0)
   add('emp_rate',np.array([],int),lambda:(lambda x:np.tile(prior,(len(x),1)),prior.nbytes,0))
  q,t=form['pmffree'];add('pmffree',q[:k],lambda:fact(q[:k]),tm+t)
  q,t=form['irtfree'];add('irtfree',q[:k],lambda:irtread(p,w,q[:k],I),ti+t)
  for nm,H,time0 in [('synfree',sync,tf),('densefree',D,td)]:
   q,t=form[nm];affine(nm,H,q[:k],t+time0)
  if num==3:
   affine('original',K,Q,ft);affine('sync',sync,Q,tf);affine('dense',D,Q,td)
   compact('oas',Q,Aoas);compact('emp',Q,Aemp);compact('equal',Q,A,np.full(15,d.mean()))
   compact('common',np.array([8*g+i for g in C for i in range(3)]))
   compact('random',np.random.default_rng(456720+b).permutation(h['J'])[:24])
   compact('three',ids(C[:3],8))
   compact('four',ids(C[:4],8))
   Q4=ids(C[:4],8)
   add('levelfour',Q4,lambda:reg('level',Q4))
   sel=np.concatenate([8*g+np.argsort(abs(mu[8*g:8*g+8]-.5),kind='stable')[:3]for g in C])
   compact('entropy',sel)
   U=permute(Y,78351+b);_,A1,d1=est(U)
   compact('shuffle',Q,A1,d1,center=mean(U),shuffle=True)
 # No test labels in the above procedures.
 Z=np.load(P/f'next{b}-test.npy').astype(float);truth=Z[:,I]
 Zperm=permute(Z,178351+b)
 for j in np.random.default_rng(61351+b).permutation(len(pending)):
  m,Q,fn,size,bits,off,gap,shuffle=pending[j]
  X=np.ascontiguousarray((Zperm if shuffle else Z)[:,Q])
  f=lambda x:fn(x).clip(0,1)
  x,ts=measure(lambda:f(X[:1]),19);u,tb=measure(lambda:f(X[:32]),9)
  pred=fn(X);v=pred.clip(0,1)
  assert v.shape==truth.shape and np.isfinite(v).all()and max(abs(u-v[:32]).max(),abs(x-v[:1]).max())<1.e-7
  Qm=np.unique(Q//8)
  rows.append(dict(tag='llm',rep=b,z1=m1[0],u1=m1[1],e1=m1[2],z2=m2[0],u2=m2[1],e2=m2[2],method=m,k=len(Q),queries=strq(Q),models=len(Qm),bits=bits,cache=size,off=off,single=ts,batch=tb,gap=gap,brier=loss(v,truth),shrink=loss((pred+correction).clip(0,1),truth),mae=np.abs((v-truth).mean(1)).mean(),alpha=alpha[T].mean()))
 return [rows]
if __name__=='__main__':launch(process,['second'],True)
