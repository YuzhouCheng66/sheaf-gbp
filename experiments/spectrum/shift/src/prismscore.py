"""All fits/designs precede evaluation. Exact affine expectations and independent Monte Carlo."""
from prismread import *
F={(z['tag'],z['rep'],int(z['fold'])):z for z in table('pre')}
def run(z,X,C,T,j,seed):
 tag=z['tag'];n=int(z['test']);G=len(C);d=G;R=48
 g=training(z,X,C,T,j,seed)[0][0];lock=F[tag,z['rep'],j]
 for k,u in g.items():assert abs(u-float(lock[k]))<1.e-9 if isinstance(u,float)else str(u)==lock[k],k
 h=fit(X,C,T);m=h['m'];pr=h['pr'];rev=h['rev'];x=h['x'];y=h['y']
 rng=np.random.default_rng(seed)
 fs=est(X,C,T,h,rng)
 base=dict(tag=tag,rep=z['rep'],fold=j,together=g['together'])
 Z,_,_,cost=load(z,'eval');U=Z[:,C];truth=Z[:,T].mean(2)
 assert len(U)==n
 if tag=='tau':
  price=cost[:,C].mean(2)
  assert np.isfinite(price).all()and (price>=0).all()
 else:price=None
 def ln(a):return ((a-truth)**2+truth*(1.-truth)).mean(axis=-1)
 def reduce(a):return np.array([a.mean()])if tag=='llm'else a
 def score(a):return ln(a).mean(0)
 rng=np.random.default_rng(seed+9071)
 I=rng.random((R,n,G,d)).argsort(3).argsort(3).astype(np.uint8)
 def obs(M):return ((I<M[None,None,:,None])*U[None]).sum(3)/M.clip(1)
 x0=obs(np.full(G,m));x3=obs(np.full(G,3))
 S=rng.random((R,n,1,d)).argsort(3).argsort(3)
 L=rng.random((R,n,G,1)).argsort(2).argsort(2)
 sh=(U[None]*(S<m)).sum(3)/m;reg=(U[None]*(((S-L)%G)<m)).sum(3)/m
 half=(L[:,:,:,0]<G//2)
 ss=U.mean(2)
 cover=x+2*half*(ss-x)
 def add(name,a,W):
  u=(a-x)@W+y
  assert u.min()>-1.e-9 and u.max()<1+1.e-9,name
  return score(u)
 W=h['W'];D=h['D'];B=h['B'];q=len(T);nu=1/m-1/d
 full=lambda w:ln((ss-x)@w+y)
 A,Q,_=quantities(U,W,x);A0,_,bet=quantities(U,B,x);A3,_,_=quantities(U,D,x)
 exact=dict(ind=full(W)+nu*A.sum(1),sh=full(W)+nu*(A.sum(1)+Q),reg=full(W)+nu*(A.sum(1)-Q/(G-1)),
  even=full(D)+(1/3-1/d)*A3.sum(1),train=full(D)+A3@(1/pr-1/d),reverse=full(D)+A3@(1/rev-1/d),
  fullcov=full(B)+nu*A0.sum(1),half=full(B)+bet/G)
 draws={k:add(k,a,w)for k,a,w in [('ind',x0,W),('sh',sh,W),('reg',reg,W),('even',x3,D),('train',obs(pr),D),('reverse',obs(rev),D),('fullcov',x0,B),('half',cover,B)]}
 def blind(a0,a3,revealed):
  observed=revealed.sum(3)/m;assert np.array_equal(a0,observed)
  nu3=3/2*a3*(1.-a3);nu0=m/(m-1)*observed*(1-observed)
  Ahat=nu3*(D**2).mean(1);V=nu0@(B**2).mean(1)
  S=W@W.T/q;np.fill_diagonal(S,0.)
  Qhat=d/(d-1)*((d/m**2)*np.sum((revealed.transpose(0,1,3,2)@S)*revealed.transpose(0,1,3,2),axis=(2,3))-
       np.sum((observed@S)*observed,axis=2))
  M=(observed-x)[:,:,:,None]*B
  bh=G*G*M.var(2,ddof=1).mean(2)-G*nu*V
  return dict(A_shared=nu*G/(G-1)*Qhat,A_ind=nu/(G-1)*Qhat,
   B_even=Ahat@(1/3-1/pr),B_reverse=Ahat@(1/rev-1/pr),D_half=bh/G-nu*V)
 blindpred=blind(x0,x3,np.where(I<m,U[None],0.))
 details=[];rows=[]
 terms=[('A_shared','sh','reg'),('A_ind','ind','reg'),('B_even','even','train'),('B_reverse','reverse','train'),('D_half','half','fullcov')]
 def costof(k):
  if k in ['train','reverse']:return pr if k=='train'else rev
  return np.full(G,3 if k=='even'else d/2 if k=='half'else m)
 for k,r,l in terms:
  a,b=reduce(exact[l]),reduce(exact[r]);u,t=reduce(draws[l]),reduce(draws[r]);raw=blindpred[k];avg=reduce(raw.mean(0));one=reduce(raw[0])
  budgetL=costof(l);budgetR=costof(r)
  cc=price@budgetL if price is not None else [''];dd=price@budgetR if price is not None else ['']
  for i in range(len(a)):
   details.append(dict(**base,task=i,contrast=k,focus=a[i],other=b[i],delta=b[i]-a[i],pre=g[k],blind=one[i],blind48=avg[i],mc=t[i]-u[i],leftcost=cc[i],rightcost=dd[i]))
 fs['regular']=(np.full(G,m),fs['focus'][1],fs['focus'][2],0.)
 fs['shared']=(np.full(G,m),fs['focus'][1],fs['focus'][2],0.)
 fs['halffixed']=(np.full(G,d//2),fs['focus'][1],fs['focus'][2],0.)
 fs['prior']=(np.zeros(G,int),lambda u:np.broadcast_to(y,(len(u),len(y))),y.nbytes,0.)
 for name in rng.permutation(list(fs)):
  M,fn,size,setup=fs[name];a=reg if name=='regular'else sh if name=='shared'else cover if name=='halffixed'else obs(M)
  f=np.ascontiguousarray(a.reshape(-1,G))
  yhat=fn(f).reshape(R,n,q)
  assert yhat.min()>=0 and yhat.max()<=1 and np.isfinite(yhat).all()
  tim=[]
  for N in [1,32]:
   v=f[:N];ts=[]
   for _ in range(11):
    st=time.perf_counter_ns();u=fn(v);ts.append(time.perf_counter_ns()-st)
   assert np.allclose(u,yhat.reshape(-1,q)[:N]);tim.append(np.median(ts)/1000)
  a=reduce(score(yhat));mae=reduce(abs((yhat-truth).mean(2)).mean(0))
  cc=price@M if price is not None else ['']
  bits=int(np.ceil(np.log2(M+1)).sum()) if name!='halffixed'else int(math.ceil(math.log2(math.comb(G,G//2)))+(G//2)*math.ceil(math.log2(d+1)))
  for i in range(len(a)):
   rows.append(dict(**base,task=i,method=name,allocation=encode(M),calls=M.sum(),bits=bits,loss=a[i],mae=mae[i],cost=cc[i],params=size,single=tim[0],batch=tim[1],setup=1.e3*setup))
 return [rows,details]
if __name__=='__main__':dispatch(run,['scores','gains'])
