"""Frozen WinoGrande replay. No prompting, no external model calls."""
from loomcore import *
import glassactive as pm
from glassreg import cv
import portclassic as cl
from scipy.special import softmax
def posterior(Z,A,T,p,w):
 X=Z[:,A];a=p[:,A].clip(1.e-14,1-1.e-14)
 return softmax(np.log(w)+X@np.log(a).T+(1-X)@np.log1p(-a).T,axis=1)@p[:,T]
def adapt(Z,C,T,p,w,k):
 # Exact one-step reduction in expected target Brier under the fitted 2PL.
 W=np.tile(w,(len(Z),1));avail=np.ones((len(Z),len(C)),bool);hist=[];I=np.arange(len(Z))
 u=p[:,T];V=u@u.T;F=p[:,C]
 for j in range(k):
  mean=W@F
  v=W[:,None,:]*(F.T[None,:,:]-mean[:,:,None])
  gain=((v@V)*v).sum(2)/(mean*(1-mean)).clip(1.e-14)
  l=np.where(avail,gain,-np.inf).argmax(1)
  avail[I,l]=False;A=C[l];hist.append(A)
  W*=np.where(Z[I,A,None],p[:,A].T,1-p[:,A].T);W/=W.sum(1,keepdims=True)
 return W@u,np.stack(hist,axis=1)
def run(b):
 Y=train[b].astype(float);Z=test[b].astype(float);C,T=np.flatnonzero(mask[b]),np.flatnonzero(~mask[b])
 J,I=ids(C),ids(T);key=np.tile(np.repeat([1.,-1.],5),32);U=key[I];y=Z[:,I]
 acc=lambda p:((p-.5)@U)/len(I)+.5
 rows=[];forms={}
 def score(name,A,fn,off,cache=0,err=0.,reps=5,rounds=1):
  (F,S),dt=measure(lambda:fn(Z),reps)
  _,sg=measure(lambda:fn(Z[:1]),7 if rounds>1 else 31)
  assert len(y)==len(F) and np.isfinite(F).all() and (F>=0).all() and (F<=1).all() and F.shape==y.shape
  assert np.isin(S,J).all() and all(len(set(v))==len(v) for v in np.atleast_2d(S))
  rows.append(dict(rep=b,method=name,k=S.shape[-1],queries=strq(A) if A is not None else '',brier=((F-y)**2).mean(),mae=np.abs(acc(F)-acc(y)).mean(),error=((F>=.5)!=y).mean(),offline_s=off,batch_s=dt,single_s=sg,prompt_bytes=lens[b,S].sum(-1).mean(),cache=cache,rounds=rounds,gap=err,forms=len({tuple(sorted(x))for x in np.atleast_2d(S)})))
 swap=np.random.default_rng(32833+b).choice([-1.,1.],320)
 for name in 'split short first oas dense pool swap'.split():
  k=7 if name=='short' else 8;mode='split' if name in ('swap','short') else name
  s=swap if name=='swap' else np.ones(320)
  def build():
   M=fit((Y-.5)*s+.5,key*s,32,'half',mode)
   if mode=='dense':M=gc.direct(M['mu'],M['L'])
   A=gc.greedy(M,C,T,k)[0];B,h=gc.readout(M,A,T,raw=name=='swap')
   if mode=='first':B=B[::2].copy()
   return M,A,B,h
  (M,A,B,h),off=measure(build,3);forms[name]=A;S=ids(A)
  def fn(z):
   if mode=='dense':X=z[:,S]
   elif name=='swap':X=(z[:,S]-.5)*s[S]+.5
   else:
    X=counts(z.reshape(-1,32,10),A)
    if mode=='first':X=X[:,::2]
   pred=(X@B+h).clip(0,1)
   if name=='swap':pred=(pred-.5)*s[I]+.5
   return pred,S
  gap=gc.baseline(M,A,T);assert gap<1e-7
  score(name,A,fn,off,B.nbytes+h.nbytes,gap)
  if name=='split':design_s=off
 X=Y.reshape(-1,32,10)
 model,fit_s=measure(lambda:pm.fit(X,C,T,b))
 for name in ['pmf','pmfct','pmfsame']:
  comp=name=='pmfct'
  def buildpm():
   A=forms['split'] if name=='pmfsame' else pm.select(model,C,T,comp,True)
   return A,pm.prepare(model,A,T,comp)
  (A,cache),dt=measure(buildpm,3);S=ids(A)
  score(name,A,lambda z:(pm.predict(pm.inputs(z.reshape(-1,32,10),A,comp),cache),S),dt+fit_s+(design_s if name=='pmfsame' else 0),sum(v.nbytes for v in cache))
 A=forms['split'];S=ids(A)
 (B,h,_),dt=measure(lambda:cv(Y[:,S],Y[:,I]),3)
 score('ridge',A,lambda z:((z[:,S]@B+h).clip(0,1),S),dt+design_s,B.nbytes+h.nbytes)
 cl.G=1;cl._width=lambda p:p
 (p,w,_),dt=measure(lambda:cl.irt(Y,key))
 def irtplan():
  mu=w@p;H=p-mu;K=H.T@(w[:,None]*H);np.fill_diagonal(K,mu*(1-mu))
  return gc.greedy(gc.direct(mu,K),C,T,8)[0]
 A,pt=measure(irtplan,3)
 for name in ['irt','irtsame']:
  if name=='irtsame':A=forms['split'];pt=design_s
  S=ids(A)
  score(name,A,lambda z:(posterior(z,S,I,p,w),S),dt+pt,p[:,np.r_[S,I]].nbytes+w.nbytes)
 score('adaptive',None,lambda z:adapt(z,J,I,p,w,80),dt,p.nbytes+w.nbytes,reps=1,rounds=80)
 A=np.random.default_rng(119003+b).permutation(C)[:8];S=ids(A)
 def simple(z):
  a=((z[:,S]-.5)@key[S])/len(S)
  return .5+a[:,None]*U,S
 score('random',A,simple,0.)
 d=Y[:,I].mean(0);r=(Y[:,S].mean(0)-.5)@key[S]/len(S)
 score('offset',A,lambda z:((d+(((z[:,S]-.5)@key[S])/len(S)-r)[:,None]*U).clip(0,1),S),0.,d.nbytes+8)
 score('mean',[],lambda z:(np.tile(d,(len(z),1)),np.array([],int)),0.,d.nbytes,rounds=0)
 return rows
if __name__=='__main__':
 with np.load(P/'lm-train.npz')as f:train,mask,lens=f['X'],f['mask'],f['lens']
 with np.load(P/'lm-test.npz')as f:test=f['X'];assert np.array_equal(mask,f['mask']) and np.array_equal(lens,f['lens'])
 collect('lm',range(len(train)),run)
