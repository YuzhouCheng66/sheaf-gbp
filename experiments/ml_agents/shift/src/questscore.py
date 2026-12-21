"""Locked test replay. No test targets are used in the fits or query designs."""
from questcore import *
from pulseexpert import pmf,two
from calpm import calibration
from glassreg import cv,logistic
from glasscat import train as cat
from scipy.special import softmax,expit,logit
from scipy.stats import spearmanr

def linfit(X,y):
 m=X.mean(0);x=X-m
 a=x.T@(y-y.mean(0))/max(1.e-10,float(np.sum(x*x)))
 return a,y.mean(0)-m@a
def ridge(Y,h,S,kind):
 X=Y[:,S];y=Y[:,h['I']]
 if kind=='raw':N=np.eye(len(S))
 elif kind=='level':N=np.ones((len(S),1))/len(S)
 else:
  g=S//8;keys=h['key'][S]
  lev=2*g+(keys<0)
  N=(lev[:,None]==np.unique(lev)).astype(float)
  if kind=='add':
   N=np.c_[N,(S[:,None]%8==np.arange(8)).astype(float)]
 W,t=linfit(X@N,y)if kind=='level'else cv(X@N,y)[:2]
 if kind=='raw':fn=lambda z:(z@W+t).clip(0,1)
 elif kind=='level':fn=lambda z:(z.mean(1,keepdims=True)@W+t).clip(0,1)
 else:fn=lambda z:((z@N)@W+t).clip(0,1)
 bits=len(S)
 if kind=='group':bits=int(np.ceil(np.log2(N.sum(0)+1)).sum())
 if kind=='level':bits=int(np.ceil(np.log2(len(S)+1)))
 return fn,W.nbytes+t.nbytes,bits,0.
def kron(Y):
 X=(Y-Y.mean(0)).reshape(len(Y),-1,8)
 a=oas(X.transpose(0,2,1).reshape(-1,X.shape[1]),assume_centered=True)[0]
 b=oas(X.reshape(-1,8),assume_centered=True)[0]
 return np.kron(a,b/max(np.trace(b)/8,1.e-8))+1.e-7*np.eye(Y.shape[1])
def run(z):
 Y,h=sample(z);tag=h['tag'];b=h['rep'];ll=tag=='llm';k=h['k']*8
 I=h['I'];cand=h['J'];mu=mean(Y);y=Y[:,I];base=dict(tag=tag,rep=b)
 rows=[];details=[];pending=[]
 def add(name,S,wrap,total=0.):
  (fn,size,bits,gap),t=measure(wrap)
  assert len(S)==len(set(S))and set(S)<=set(cand) and len(S)in [0,k,k-8]
  pending.append((name,S.copy(),fn,size,bits,gap,total+t))
 def gauss(name,K,Q,ft,mode='dense'):
  def make():
   if mode=='orbit':return fastfn(A,B,Q,I,mu)
   if mode=='drop':return compfn(K,Q,I,mu,h,True)
   if mode in ('old','first'):return compfn(K,Q,I,mu,h,mode=='first')
   if mode=='cal':
    L,u=sloped(K,Q,I,mu)
    f,n=calibration(Y,Q,I,np.ones(Y.shape[1]),'mean',L,u)
    return f,L.nbytes+u.nbytes+n,len(Q),0.
   if mode=='irt':
    V=p[:,Q].clip(1.e-14,1-1.e-14);right=p[:,I].copy()
    W=logit(V).T.copy();bias=np.log(w)+np.log1p(-V).sum(1)
    return lambda x:softmax(x@W+bias,axis=1)@right,W.nbytes+bias.nbytes+right.nbytes,len(Q),0.
   return densefn(K,Q,I,mu)
  add(name,Q,make,ft)
 (L,K,A,B,gap,wt),ft=measure(lambda:primary(Y,h))
 S,dt=measure(lambda:design(L,h))
 F,df=measure(lambda:design(L,h,True))
 if ll or not b:
  plan=next(a for a in table('forecast')if a['tag']==tag and int(a['rep'])==b)
  assert plan['queries']==strq(S) and plan['free']==strq(F) and wt==float(plan['weight'])
 t=ft+dt
 gauss('main',L,S,t,'orbit' if ll else 'old')
 gauss('short',L,S[:-8],t,'orbit' if ll else 'old')
 gauss('free',L,F,ft+df)
 gauss('freeshort',L,F[:-8],ft+df)
 gauss('exact',L,S,t)
 if ll:
  gauss('drop',joint(A,mix(B,0)),S,t,'drop')
  gauss('scramble',altered(Y,h,A,wt),S,t)
  gauss('kron',kron(Y),S,t)
  gauss('morig',K,S,t,'old')
  # A second, simple crossed covariance control using OAS in both sectors.
  X=Y.reshape(len(Y),-1,8);a=oas(X.mean(2)*np.sqrt(8))[0]
  a+=np.eye(len(a))*1.e-6
  gauss('meanOAS',joint(a,B),S,t)
  # Same 8 chosen formats at four models vs four formats per model on all eight.
  strat=np.concatenate([8*g+np.array([(4*j+i)%8 for i in range(4)]) for j,g in enumerate(h['C'])])
  gauss('balanced',L,strat,ft)
 else:
  K=old(Y,h,'first')
  gauss('morig',K,S,t,'first')
 testK=old(Y,h,'split'if ll else 'first')
 assert abs(testK-K).max()<1.e-8
 (_,ts)=measure(lambda:old(Y,h,'split'if ll else 'first'))
 Q,td=measure(lambda:design(K,h))
 gauss('orig',K,Q,ts+td,'old' if ll else 'first')
 def irt():
  return two(Y,dict(h,key=np.ones(Y.shape[1])))
 for nm,fun,mode in [
   ('oas',lambda:old(Y,h,'oas'),'old'),
   ('dense',lambda:oas(Y)[0]+np.eye(Y.shape[1])*1.e-6,'dense'),
   ('pmf',lambda:pmf(Y,h,b)['L'],'cal'),
   ('irt',irt,'irt')]:
  info,cost=measure(fun)
  if nm=='irt':
   model,p,w=info;H=model['L']
  else:H=info
  Q,td=measure(lambda:design(H,h))
  gauss(nm,H,Q,td+cost,mode);gauss('m'+nm,H,S,cost,mode)
  if nm=='pmf':
   gauss('plain',H,Q,td+cost)
   gauss('mplain',H,S,cost)
  if nm!='oas':
   q0,t0=measure(lambda:design(H,h,True))
   gauss('f'+nm,H,q0,t0+cost,mode)
 for name,typ in [('ridge','raw'),('group','group'),('level','level')]+([('add','add')]if ll else []):
  add(name,S,lambda:ridge(Y,h,S,typ))
 def fitlog():
  V,u,_=logistic(Y[:,S],y);return lambda x:expit(x@V+u),V.nbytes+u.nbytes,k,0.
 def fitcat():
  fn,_=cat(Y[:,S],y,b);return fn,'',k,0.
 add('logit',S,fitlog);add('cat',S,fitcat)
 add('mean',np.array([],int),lambda:(lambda x:np.broadcast_to(mu[I],(len(x),len(I))),mu[I].nbytes,0,0.))
 r=np.random.default_rng(920911+b);Q=r.permutation(cand)[:k]
 add('random',Q,lambda:ridge(Y,h,Q,'level'))
 def offset(S):
  u=mu[I]-mu[S].mean()
  return lambda x:(x.mean(1,keepdims=True)+u).clip(0,1),u.nbytes,int(np.ceil(np.log2(len(S)+1))),0.
 add('shift',S,lambda:offset(S))
 if not ll:
  scores=Y[:,cand].mean(0)
  ok=(scores>=.30)&(scores<=.70)
  Q=np.r_[r.permutation(cand[ok]),r.permutation(cand[~ok])][:k]
  add('medium',Q,lambda:ridge(Y,h,Q,'level'));add('mediumshift',Q,lambda:offset(Q))
  def odds():
   q=logit(mu[I]);a=logit(mu[S].mean())
   return lambda x:expit(q-a+logit((x.sum(1,keepdims=True)+1)/(len(S)+2))),q.nbytes+8,7,0.
  add('odds',S,odds)
 # First access to this panel's evaluation block.
 Z,idx,price,api=sample(z,True)
 targets=Z[:,I];true=targets.mean(1);n=len(Z)
 if not ll:
  outside=np.repeat(np.array([v['repo']!='django/django'for v in table('groups')])[h['T']],8)
 for j in np.random.default_rng(14597+b).permutation(len(pending)):
  nm,q,fn,size,bits,gap,offline=pending[j]
  x=np.ascontiguousarray(Z[:,q])
  fv=fn(x)
  u,st=measure(lambda:fn(x[:1]),11 if nm!='cat'else 3)
  v,bt=measure(lambda:fn(x[:32]),7 if nm!='cat'else 3)
  assert fv.shape==targets.shape and fv.min()>=0 and fv.max()<=1
  assert max(abs(fv[:1]-u).max(),abs(fv[:32]-v).max())<1.e-7
  errs=(fv-targets)**2;score=fv.mean(1);mae=abs(score-true)
  rho=float(spearmanr(true,score).statistic)if np.ptp(score)>1.e-11 and np.ptp(true)>0 else ''
  choice=''
  if ll:
   chosen=fv.reshape(n,-1,8).mean(2).argmax(1)
   choice=targets.reshape(n,-1,8).mean(2)[np.arange(n),chosen].mean()
  rows.append(dict(**base,method=nm,queries=strq(q),k=len(q),bits=bits,cache=size,off=offline,single=st,batch=bt,batchn=min(n,32),gap=gap,brier=errs.mean(),mae=mae.mean(),bias=(score-true).mean(),rank=rho,pick=choice))
  if not ll:
   for j,id in enumerate(idx):
    paid=np.isfinite(price[j]).all() and (price[j]>=0).all()
    details.append(dict(**base,idx=id,method=nm,loss=errs[j].mean(),outside=errs[j,outside].mean(),mae=mae[j],pred=score[j],truth=true[j],cost=price[j,q].sum() if paid else '',api=api[j,q].sum() if paid else '',full=price[j,cand].sum() if paid else ''))
 return rows,details
if __name__=='__main__':launch(run,['scores','agents'])
