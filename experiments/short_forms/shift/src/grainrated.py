"""Post-forecast scorer. Benchmark baselines use the original Wino implementation."""
from graincore import *
import loomlm as lm
@lru_cache(None)
def plans():return {(x['tag'],x['idx']):x for x in table('train')}
def run(z):
 Y,h,l=sample(z);Z,_,l2=sample(z,'test')
 assert np.array_equal(l,l2)
 F=plans()[z['tag'],z['idx']];M,A,p=getfit(Y,h);assert strq(A)==F['queries']
 J=p['J'];I=h['I'];K=h['key'][I];y=Z[:,I];x=np.ascontiguousarray(Z[:,J])
 assert int(F['prompt'])==int(l[J].sum())
 L=M['L'];W=np.linalg.solve(L[np.ix_(J,J)],L[np.ix_(J,I)])
 gap=max(np.abs(W-p['B']).max(),np.abs(M['mu'][I]-M['mu'][J]@W-p['t']).max())
 assert gap<1.e-8
 out=[];means={}
 keep=None
 if z['mode']=='main':
  with np.load(P/'unseen.npz')as q:keep=q['unseen'][int(z['rep'])]
  assert len(keep)==64 and keep.sum()==64-int(z['old_test'])
 def add(m,Q,S,fn,cache,bits,off):
  pred,bt=measure(lambda:fn(x),9);q,st=measure(lambda:fn(x[:1]),25)
  assert pred.shape==y.shape and np.isfinite(pred).all() and abs(pred[:1]-q).max()<1.e-8
  err=pred-y;means[m]=(err*err).mean()
  out.append(dict(**base(z),method=m,k=len(S),queries=strq(Q),brier=means[m],mae=np.abs(err@K/len(I)).mean(),error=((pred>=.5)!=y).mean(),offline_s=off,batch_s=bt,single_s=st,prompt_bytes=l[S].sum(),cache=cache,rounds=1,gap=gap,forms=1,bits=bits,new_brier=np.square(err[keep]).mean() if keep is not None and keep.any()else ''))
 fit=float(F['fit_s']);grid=fit+float(F['grid_s']);U=p['U'];Q=p['Q']
 B={}
 for m,src in [('c',p),('r',p),('nullc',p),('nullr',p),('oasc',None),('oasr',None)]:
  if src is None:src=feed(Y,h,A,model(Y,h,'oas'))
  B[m]=path(src,m.endswith('c'),m.startswith('null'))[int(F[m])]
 B.update(u=projected(p,B['r']),direct=W,split=p['B'])
 for m,w in B.items():
  intercept=p['mu']-p['m']@w
  short=m in ['c','u','nullc','oasc','split']
  if short:
   beta=np.ascontiguousarray(U.T@w/np.sqrt(5.))
   assert abs(Q@beta-w).max()<1.e-8
   encode=lambda x:x.reshape(len(x),16,5).sum(2)
  else:beta=np.ascontiguousarray(w);encode=lambda x:x
  add(m,A,J,lambda x:(encode(x)@beta+intercept).clip(0,1),beta.nbytes+intercept.nbytes,48 if short else 80,fit if m in ['direct','split']else grid)
 assert abs(means['split']-means['direct'])<1.e-10
 if z['mode']=='main':
  def one():
   V=Y[:,J]@h['key'][J];a=V.mean();T=Y[:,I];b=T.mean(0)
   w=(V-a)@(T-b)/max(1.e-10,(V-a)@(V-a))
   return w,b-a*w
  (w,t),secs=measure(one,3)
  add('total',A,J,lambda x:((x@h['key'][J])[:,None]*w+t).clip(0,1),w.nbytes+t.nbytes,7,fit+secs)
  lm.train,lm.mask,lm.lens=arrays(z['tag'],'train');lm.test=arrays(z['tag'],'test')[0]
  for v in lm.run(int(z['idx'])):
   m=v['method']
   if m=='split':
    assert strq(A)==v['queries'] and abs(v['brier']-means[m])<1.e-10
    continue
   if m in ('swap','random','offset','mean','pmfct','short'):continue
   if m in ('pmfsame','irtsame','ridge'):assert strq(A)==v['queries']
   bits=48 if m in ('pool','oas')else 32 if m=='first'else 80
   assert v.pop('rep')==int(z['rep'])==int(z['idx'])
   out.append(dict(**base(z),**v,bits=bits,new_brier=''))
 return out
if __name__=='__main__':collect('score',run)
