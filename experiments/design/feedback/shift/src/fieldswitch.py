from fieldlib import *
from grovecore import raw
idx=int(sys.argv[1]);panel=idx//3;sh=idx%3
src=['digits','har','pems04','pems08'][panel]
data=list(raw([0,6,7,8][panel]));_,x,y,n,s,unit=data[0]
if panel<2:
 names=[r[0]for r in data]
 A=[r[1]for r in data];B=A
else:
 names=['block'+str(i)for i in range(6)]
 A=np.array_split(x,6,1)
 # x contains all but last time step. Align final row using the original raw next-step target
 B=np.array_split(np.concatenate(y,axis=1),6,1)
def std(x):
 sd=x[:n].std(0);sd[sd<1e-12]=1.
 return (x-x[:n].mean(0))/sd
A=[std(x)for x in A];B=[std(y)/np.sqrt(y.shape[1])for y in B]
class Map:
 def __init__(self,x):
  d,U=np.linalg.eigh(x[:n].T@x[:n]/n)
  v=U[:,::-1][:,:32]
  self.Z=x@v/np.sqrt(np.maximum(0,d[::-1][:32])+ridge)
  self.D=[self.Z[:n].T@y[:n]/n for y in B]
  self.G=np.array([t@t.T for t in self.D])
 def spec(self,w):
  D=np.einsum('i,ijk->jk',w,self.G)
  a,U=np.linalg.eigh(D)
  return np.array([a[-1],a[-16:].sum()]),U[:,::-1][:,:16]
 def loss(self,U,w,k):
  z=self.Z@U[:,:k];d=4*np.sqrt(np.mean(z[:n]**2,axis=0))/127
  d[d<1e-12]=1.
  q=np.rint(z[s:]/d).clip(-127,127).astype(np.int8)
  wire=np.pad(q,((0,0),(0,k-q.shape[1]))).tobytes()
  assert len(wire)==len(q)*k
  r=np.frombuffer(wire,dtype=np.int8).reshape(len(q),k)[:,:len(d)]*d
  acc=np.zeros(2)
  for a in np.nonzero(w)[0]:
   O=U[:,:k].T@self.D[a]
   for j,Z in enumerate((z[s:],r)):
    acc[j]+=w[a]*np.mean(((B[a][s:]-Z@O)**2).sum(1))
  return acc
M=[Map(x)for x in A]
stats=[];detail=[]
for i,(l,r)in enumerate(itertools.combinations(range(6),2)):
 if i%3!=sh:continue
 U=[l,r];T=[j for j in range(6) if j not in U]
 w0=np.zeros(6);w0[T]=.25
 fw=np.stack([M[j].spec(w0)[0]for j in U])
 def plan(eta):
  win=(-np.inf,None)
  for mask in range(8):
   w=np.zeros(6);w[[v for b,v in enumerate(T) if mask>>b&1]]=.25
   w=eta*w+(1-eta)*w.sum()*w0
   score=0;parts=[]
   for ww in [w,w0-w]:
    val=np.stack([M[j].spec(ww)[0]for j in U]).mean(1)
    a=val.argmax();score+=val[a];parts.append((U[a],ww))
   if score>win[0]:win=(score,(mask,parts))
  return win
 gain=fw.max(0).mean()
 def evaluate(parts,k):return sum(M[j].loss(M[j].spec(w)[1],w,k)for j,w in parts if w.sum()>1e-12)
 ww=np.mean([evaluate([(U[a],w0)],k)for a,k in zip(fw.argmax(0),(1,16))],axis=0)
 none=fw.mean(1).max()
 threshold=0.
 if gain-none>1e-10:
  threshold=2.
  if plan(1)[0]>gain+1e-10:
   lo=0.;hi=1.
   for it in range(23):
    mid=(lo+hi)/2
    if plan(mid)[0]>gain:hi=mid
    else:lo=mid
   threshold=hi
 for e in [0,.1,.25,.5,.75,.9,1]:
  g,(m,pp)=plan(e)
  q=np.mean([evaluate(pp,k)for k in (1,16)],axis=0)
  stats.append(dict(src=src,pair=i,l=names[l],r=names[r],dl=A[l].shape[1],dr=A[r].shape[1],eta=e,threshold=threshold,mask=m,w1=fw[:,0].argmax(),w16=fw[:,1].argmax(),s0=U.index(pp[0][0]),s1=U.index(pp[1][0]),none=none,width=gain,task=g,gap=g-gain,wloss=ww[1],tloss=q[1],test=ww[1]-q[1],ff=ww[0]-q[0]))
 print(i,threshold,flush=True)
table('switch'+str(idx),stats)
