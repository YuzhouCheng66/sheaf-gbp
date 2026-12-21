"""Cross-fit a correction on the training rows only. Same held-out tasks as prismfield."""
from prismfield import structure
from prismcore import *
def predict(X,C,T):
 out=[];d=len(C)
 for s in range(d):
  _,y,_,_,g,_=structure(X,C,T,s)
  out.append((g.clip(0,1),y))
 return np.array(out)
def stats(Z,C,T,F):
 d=len(C);i=(Z[:,C].transpose(2,0,1)@(2**np.arange(d-1,-1,-1))).astype(int)
 t=Z[:,T].mean(2);v=t*(1.-t);u=np.arange(d)[:,None]
 g=F[u,0,i];b=F[u,1,i];r=t-g;f=b-g
 return np.stack([(r*r+v).mean((0,2)),(r*f).mean((0,2)),(f*f).mean((0,2))],1)
def run(z,X,C,T,j,seed):
 idx=np.random.default_rng(seed+4501).permutation(len(X))%4
 tr=np.concatenate([stats(X[idx==i],C,T,predict(X[idx!=i],C,T))for i in range(4)])
 p,q=tr[:,1:].T
 gain=2*p-q;se=gain.std(ddof=1)/np.sqrt(len(X))
 alpha=p.mean()/q.mean().clip(1.e-15);gate=int(gain.mean()>2*se);a=np.clip(alpha,0.,1.)
 F=predict(X,C,T);Z=load(z,'eval')[0]
 D=stats(Z,C,T,F)
 if z['tag']=='llm':D=D.mean(0,keepdims=True)
 rows=[]
 for task,(base,c,h)in enumerate(D):
  risk=lambda w:base+w*w*h-2*w*c
  rows.append(dict(tag=z['tag'],rep=z['rep'],fold=j,task=task,gaussian=base,binary=risk(1.),mix=risk(a),gate=risk(gate),C=c,H=h,alpha=alpha,a=a,switch=gate,cv=gain.mean(),se=se))
 return [rows]
if __name__=='__main__':dispatch(run,['gate'])
