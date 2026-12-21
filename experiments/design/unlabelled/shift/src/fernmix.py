from fernconfirm import fit,prep,targets
from fernscore import *
from math import sqrt,log
def calc(x,law,u,mode):
 I=sets(12);N=len(x);M=len(I)
 B=meta(12,2,law);prior=.7*B+.3/M
 risk=(x[:,I].mean(2)-x.mean(1)[:,None])**2
 t=perf_counter()
 cnt=np.zeros(M);tot=np.zeros(M)
 L=[];H=log(N);s=0.;v=0.;q=0.;h=0.;lo=0
 while lo<N:
  hi=min(N,max(512,lo*2))
  if not lo:A=prior
  else:
   est=(tot+8*tot.sum()/lo)/(cnt+8);f=max(.1,512/(lo+512))
   A=(1-f)*assign(-est)+f*prior
  D=A-B
  if mode=='mix':
   Q=B.cumsum();J=A.cumsum()-Q;Q[-1]=1.;J[-1]=0.
   W=np.empty(hi-lo);alpha=np.empty(hi-lo);ids=np.empty(hi-lo,dtype=int)
   for i in range(lo,hi):
    eta=min(.5,sqrt(H/(1+v)))
    z=eta*s
    w=.5+.5*z/(2+sqrt(4+z*z))
    j=np.searchsorted(Q+w*J,u[i])
    p=x[i,I[j,0]]-x[i,I[j,1]]
    g=p*p*D[j]/(B[j]+w*D[j])
    a=(min(w,1-w)*g)**2
    s+=g;q+=w*g;v+=a;h+=eta*a
    W[i-lo]=w;ids[i-lo]=j
  else:
   W=np.full(hi-lo,.5 if mode=='half'else 1.)
   ids=np.searchsorted(np.r_[np.cumsum(B+W[0]*D)[:-1],1.],u[lo:hi])
  a=x[np.arange(lo,hi)[:,None],I[ids]]
  np.add.at(cnt,ids,1.);np.add.at(tot,ids,(a[:,0]-a[:,1])**2)
  L.append((lo,hi,A,W));lo=hi
 sec=perf_counter()-t
 assert cnt.sum()==N
 R=[];E=[];weights=[]
 for lo,hi,A,W in L:
  assert abs(A@incidence(I)-1/6).max()<1e-8 and W.min()>=0 and W.max()<=1
  r=risk[lo:hi]@A;b=risk[lo:hi]@B
  R.extend(W*r+(1-W)*b);E.extend(r);weights.extend(W)
 # comparator smoothing penalty u=1/N or (1-1/N)
 bound=0.;diff=0.
 if mode=='mix':
  bound=H/min(.5,sqrt(H/(1+v)))+h
  diff=max(s/N,s*(1-1/N))-q
  assert diff<=bound+1.e-7,(diff,bound)
 return dict(mode=mode,uniform=risk.mean(),meta=risk.mean(0)@B,risk=np.mean(R),proposal=np.mean(E),weight=np.mean(weights),lastw=np.mean(weights[N//2:]),sec=sec,variation=v,upper=(bound+1)/4/N if mode=='mix'else 0.,check=diff)
def run(j):
 if j<48:
  name=identity(j);_,_,P=fetch(j);v=P[512:-1024];source='original'
 else:
  k=j-48;law='bags'if k>=12 else 'views';seed=(k//6)%2;key=k%6
  x,y,rec=prep(key)
  with open('results/shift/fern-input%d.csv'%key)as f:assert next(csv.DictReader(f))['sha']==rec['sha']
  v,_=fit(x,y,key,seed,law);name=dict(task=targets[key],seed=seed,law=law);source='added'
 out=[]
 for shift in [0,1]:
  x=v.copy()
  if shift:x[len(x)//2:]=x[len(x)//2:,np.random.default_rng(215421+j).permutation(12)]
  for draw in range(8):
   u=np.random.default_rng(4530000+10*j+draw).uniform(size=len(x))
   for mode in ['adapt','half','mix']:
    out.append(dict(source=source,**name,shift=shift,draw=draw,**calc(x,name['law'],u,mode)))
 print(j,'OK',flush=True)
 return out
if __name__=='__main__':
 i,n=map(int,sys.argv[1:])
 put('mix'+str(i),[r for j in range(i,72,n)for r in run(j)])
