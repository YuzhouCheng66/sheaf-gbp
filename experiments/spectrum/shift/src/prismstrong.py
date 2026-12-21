"""Free model-template cells, no rate-only restriction on the competing methods."""
from prismread import *
import questcore as qc
from pulseexpert import pmf as cellpmf,two
from calpm import calibration
def run(z,X,C,T,j,seed):
 if z['tag']!='llm':return [[]]
 b=int(z['rep']);Y=X.reshape(64,120);I=qc.ids(T,8);J=qc.ids(C,8);mu=qc.mean(Y)
 h=dict(tag='llm',rep=b,C=C,T=T,J=J,I=I,d=8,k=4,key=np.ones(120),dom=np.zeros(15,int))
 r=np.random.default_rng(39145+b);out=[];models=[];clock=time.perf_counter
 for nm in ['pmf','irt','dense','joint','block']:
  a=clock()
  if nm=='pmf':K=cellpmf(Y,h,b)['L']
  if nm=='irt':M,p,w=two(Y,h);K=M['L']
  if nm=='dense':K=oas(Y)[0]+1.e-6*np.eye(120)
  if nm=='joint':K=qc.primary(Y,h)[0]
  if nm=='block':K=qc.old(Y,h)
  ft=clock()-a
  for k in [8,16,24,32]:
   a=clock();S=lo.pc.fullseq(K,J,I,k)[0];W,c=qc.sloped(K,S,I,mu)
   size=W.nbytes+c.nbytes
   if nm=='pmf':
    fn,extra=calibration(Y,S,I,h['key'],'mean',W,c);size+=extra
   elif nm=='irt':
    V=p[:,S].clip(1.e-14,1-1.e-14);A=logit(V).T.copy();u=np.log(w)+np.log1p(-V).sum(1);H=p[:,I].copy()
    fn=lambda x,A=A,u=u,H=H:softmax(x@A+u,axis=1)@H
    size=A.nbytes+u.nbytes+H.nbytes
   else:fn=af(W,c)
   models.append((nm,S,fn,size,ft+clock()-a))
 Z=load(z,'eval')[0].reshape(-1,120);truth=Z[:,I]
 for l in r.permutation(len(models)):
  nm,S,fn,size,sec=models[l]
  assert len(S)==len(set(S))and set(S)<=set(J)
  x=np.ascontiguousarray(Z[:,S]);p=fn(x);q=p.reshape(-1,7,8).mean(2).repeat(8,axis=1)
  assert p.shape==truth.shape and p.min()>=0 and p.max()<=1
  tm=[]
  for _ in range(15):
   a=time.perf_counter_ns();p0=fn(x[:1]);tm.append((time.perf_counter_ns()-a)*.001)
  assert np.max(abs(p[:1]-p0))<1.e-8
  out.append(dict(tag='llm',rep=b,fold=j,method=nm,calls=len(S),loss=np.mean((p-truth)**2),group=np.mean((q-truth)**2),params=size,single=np.median(tm),fitms=sec*1.e3,cells=encode(S)))
 return [out]
if __name__=='__main__':dispatch(run,['strong'])
