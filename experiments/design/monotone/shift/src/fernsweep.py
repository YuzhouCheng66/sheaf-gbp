from fernconfirm import prep,fit,targets
from fernscore import *
def file(j):
 if j<48:
  name=identity(j);_,_,P=fetch(j);return name,P[512:-1024],'original'
 k=j-48;law='bags'if k>=12 else 'views';seed=(k//6)%2;key=k%6
 x,y,rec=prep(key)
 with open('results/shift/fern-input%d.csv'%key)as f:assert next(csv.DictReader(f))['sha']==rec['sha']
 v,_=fit(x,y,key,seed,law)
 return dict(task=targets[key],seed=seed,law=law),v,'added'
def replay(x,u,R,I,prior,mode):
 N,n=x.shape;M=len(I);p0=.7*prior+.3/M;cnt=np.zeros(M);tot=np.zeros(M);sq=tot.copy()
 d=p0;violation=0.;b=0;pol=[]
 L=np.log(2*M*N/.05)
 for i in range(0,N,128):
  if i in (512,1024,2048,4096,8192):
   e=(tot+8*tot.sum()/i)/(cnt+8);f=max(.1,512/(i+512))
   d=(1-f)*assign(-e,n)+f*p0
  p=d
  if mode!='adapt':
   C=np.maximum(1,cnt);mean=tot/C
   if mode=='hoeff':r=np.sqrt(L/(2*C))
   else:
    H=L+np.log(2);J=L+np.log(4)
    var=np.maximum(0,sq-tot**2/C)/np.maximum(C-1,1.)
    r=np.minimum(np.sqrt(H/(2*C)),np.sqrt(2*var*J/C)+7*J/(3*np.maximum(1,C-1)))
   lo=np.maximum(0,mean-r);up=np.minimum(1,mean+r);rad=.5*(up-lo)
   a=assign(-up,n)
   if a@up-d@lo>4*d@rad:p=a;b+=128
   violation=max(violation,a@up-p@lo-4*p@rad)
  idx=np.searchsorted(np.r_[np.cumsum(p)[:-1],1.],u[i:i+128])
  y=x[np.arange(i,i+128)[:,None],I[idx]]
  reward=(y[:,0]-y[:,1])**2
  np.add.at(cnt,idx,1);np.add.at(tot,idx,reward);np.add.at(sq,idx,reward**2)
  pol.append(p)
  if i+128 in [1024,4096,N]:
   h=i+128;A=np.array(pol)
   assert abs(A@incidence(I)-2/n).max()<1e-9 and violation<1e-9 and A.min()>=0
   cost=R[:h//128].mean(0);opt=assign(cost,n)
   yield dict(mode=mode,T=h,risk=(R[:h//128]*A).sum(1).mean(),prior=cost@prior,uniform=cost.mean(),opt=cost@opt,bump=b/h,viol=violation)
def run(j):
 name,x,source=file(j);out=[];order=np.random.default_rng(830121+j).permutation(4)
 a=np.arange(12).reshape(4,3) if name['law']=='views'else np.arange(12).reshape(3,4).T
 for k in [2,3,4]:
  n=k*3
  cols=a[order[:k]].ravel() if k<4 else a.ravel()
  z=x[:,cols];I=sets(n);p=meta(n,2,'views')
  R=((z[:,I].mean(2)-z.mean(1)[:,None])**2).reshape(72,128,-1).mean(1)
  for draw in range(4):
   u=np.random.default_rng(98011+j*10+draw).uniform(size=len(z))
   for quality in [0,.5,1]:
    for mode in (['adapt','hoeff','eb']if quality==1 else ['adapt']):
     for r in replay(z,u,R,I,quality*p+(1-quality)/len(I),mode):
      out.append(dict(**name,source=source,n=n,draw=draw,quality=quality,**r))
 print(j,'OK',flush=True)
 return out
if __name__=='__main__':
 i,n=map(int,sys.argv[1:])
 put('sweep'+str(i),[r for j in range(i,72,n)for r in run(j)])
