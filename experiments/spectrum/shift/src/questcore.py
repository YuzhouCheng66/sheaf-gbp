"""Fixed forms, exact Gaussian readouts and simultaneous-template symmetry."""
import numpy as np,csv,traceback,time,sys
from pathlib import Path
from scipy.linalg import helmert,block_diag
from sklearn.covariance import oas
import loomcore as lo
from glasscore import ids,measure,strq,c,clock
P=Path('private/quest');R=Path('results/shift')
def table(label):
 with (R/('quest-'+label+'.csv')).open()as f:return list(csv.DictReader(f))
def write(label,rows):
 with (R/('quest-'+label+'.csv')).open('x')as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 print(label,len(rows),flush=True)
def launch(fn,labels,first=False):
 try:
  panels=table('panel')
  if first:panels=[z for z in panels if z['tag']=='llm'or z['rep']=='0']
  rows=[fn(z)for j,z in enumerate(panels)if j%c.size==c.rank]
  merged=c.gather(rows,root=0)
  if c.rank==0:
   for i,label in enumerate(labels):
    data=[v for part in merged for r in part for v in r[i]]
    write(label,sorted(data,key=lambda u:(u['tag'],int(u['rep']))))
 except BaseException:
  traceback.print_exc();c.Abort(1)
def sample(z,test=False):
 tag=z['tag'];b=int(z['rep'])
 with np.load(P/(tag+str(b)+('-test.npz' if test else '-train.npz')))as f:
  if test:return f['Z'].astype(float),f['ids'],f['cost'],f['api']
  C,T=f['C'],f['T']
  return f['Y'].astype(float),dict(tag=tag,rep=b,C=C,T=T,J=ids(C,8),I=ids(T,8),d=8,k=4 if tag=='llm'else 8,key=f['key'].astype(float),dom=f['repo'])
def sub(K,Q,T):return K[np.ix_(Q,T)]
def direct(K,S,I):
 return np.linalg.solve(sub(K,S,S),sub(K,S,I))
def design(K,h,free=False):
 if free:return lo.pc.fullseq(K,h['J'],h['I'],h['k']*8)[0]
 m=dict(C=K,L=K,r=8,m=8,B=None)
 return ids(lo.gc.greedy(m,h['C'],h['T'],h['k'])[0],8)
def mean(Y):return (Y.sum(0)+1.)/(len(Y)+2.)
def old(Y,h,mode='split'):
 s=h['key']
 M=lo.fit((Y-.5)*s+.5,s,len(s)//8,'half',mode,h['dom'])
 return M['L']*s*s[:,None]
def sloped(K,S,I,mu):
 B=direct(K,S,I)
 return B,mu[I]-mu[S]@B
def densefn(K,S,I,mu):
 B,u=sloped(K,S,I,mu)
 return lambda x:(x@B+u).clip(0.,1.),B.nbytes+u.nbytes,len(S),0.
def compfn(K,S,I,mu,h,single=False):
 s=h['key'][S]
 if single:s=np.ones(len(S))
 F=(np.arange(len(s))//8)*2+(s<0)
 N=np.eye(2*len(S)//8)[F];N=N[:,N.sum(0)>0]
 bits=sum(int(np.ceil(np.log2(np.prod(np.unique(v,return_counts=True)[1]+1))))for v in F.reshape(-1,8))
 B,u=sloped(K,S,I,mu)
 W=N.T@B/N.sum(0)[:,None]
 gap=float(abs(B-N@W).max());assert gap<1.e-7,gap
 return lambda x:((x@N)@W+u).clip(0.,1.),W.nbytes+u.nbytes,bits,gap
U=helmert(8)
H=np.ones((8,8))/8
G=np.eye(8)-H
def sectors(Y,h,K):
 g=Y.shape[1]//8
 A=K.reshape(g,8,g,8).sum((1,3))/8
 X=(Y-Y.mean(0)).reshape(len(Y),g,8)@U.T
 V=np.einsum('ngi,nhi->igh',X,X)/len(Y)
 B=V.mean(0)+1.e-6*np.eye(g)
 return A,B,float(np.linalg.norm(V-B)/max(np.linalg.norm(B)*np.sqrt(7),1.e-9))
def joint(A,B):
 return np.kron(A,H)+np.kron(B,G)
def mix(B,w):return w*B+(1-w)*np.diag(np.diag(B))
def fastfn(A,B,S,I,mu):
 q=S[::8]//8;t=I[::8]//8
 assert np.array_equal(S,ids(q,8))and np.array_equal(I,ids(t,8))
 W=direct(A,q,t);V=direct(B,q,t)
 W0=(W-V).T.copy();V0=V.T.copy()
 def r(x):
  z=x.reshape(-1,len(q),8)
  return (V0@z+W0@z.mean(2,keepdims=True)).reshape(len(x),-1)
 u=mu[I]-r(mu[None,S])[0]
 b,d=sloped(joint(A,B),S,I,mu)
 gap=max(abs(r(np.eye(len(S)))-b).max(),abs(u-d).max())
 assert gap<1.e-8
 return lambda x:(r(x)+u).clip(0.,1.),W0.nbytes+V0.nbytes+u.nbytes,len(S),gap
def loss(a,b):return np.mean((a-b)**2)
GRID=[0.,.25,.5,.75,1.]
def primary(Y,h):
 K=old(Y,h)
 if h['tag']=='swe':return K,K,None,None,0.,-1
 values=[]
 for v in np.array_split(np.arange(len(Y)),4):
  X=np.delete(Y,v,axis=0)
  A,B,_=sectors(X,h,old(X,h))
  scores=[]
  for w in GRID:
   L=joint(A,mix(B,w));s=design(L,h)
   fn=densefn(L,s,h['I'],mean(X))[0]
   scores.append(loss(fn(Y[v][:,s]),Y[v][:,h['I']]))
  values.append(scores)
 w=GRID[int(np.mean(values,0).argmin())]
 A,B,gap=sectors(Y,h,K);B=mix(B,w)
 return joint(A,B),K,A,B,gap,w
def scramble(Y,h):
 gen=np.random.default_rng(921461+h['rep'])
 j=np.hstack([8*i+gen.permutation(8)for i in range(Y.shape[1]//8)])
 return Y[:,j],np.argsort(j)
def altered(Y,h,A,w):
 Z,order=scramble(Y,h)
 _,B,_=sectors(Z,h,old(Z,h));return sub(joint(A,mix(B,w)),order,order)
def riskcheck(L,A,B,S,I):
 q=S[::8]//8;t=I[::8]//8
 g=np.trace(sub(B,t,q)@direct(B,q,t))*7
 g0=np.trace(sub(A,t,q)@direct(A,q,t))
 g1=np.trace(sub(L,I,S)@direct(L,S,I))
 assert abs(g1-g0-g)<1.e-7 and g>=-1.e-9
 return g/len(I)
def forecast(Y,h):
 L,K,A,B,gap,w=primary(Y,h)
 S=design(L,h);I=h['I']
 if A is not None:
  risk=riskcheck(L,A,B,S,I)
  pre=fastfn(A,B,S,I,mean(Y))
 else:
  risk=-1;pre=compfn(L,S,I,mean(Y),h)
 return dict(tag=h['tag'],rep=h['rep'],queries=strq(S),free=strq(design(L,h,True)),weight=w,
             hetero=gap,contrast_risk=risk,check=pre[3],bits=pre[2],cache=pre[1])
def train(z):
 Y,h=sample(z)
 row=forecast(Y,h);pairs=[]
 for v in np.array_split(np.arange(len(Y)),4):
  X=np.delete(Y,v,axis=0);m=mean(X);I=h['I']
  L,K,A,B,_,w=primary(X,h);s=design(L,h)
  def ev(D):return loss(densefn(D,s,I,m)[0](Y[v][:,s]),Y[v][:,I])
  r=ev(L);f=ev(old(X,h,'first'));o=ev(old(X,h,'oas'));d=ev(oas(X)[0]+np.eye(X.shape[1])*1.e-6)
  if A is not None:
   a=ev(joint(A,mix(B,0)));b=ev(altered(X,h,A,w))
  else:a=b=f
  pairs.append([r,a-r,b-r,f-r,o-r,d-r])
 row.update(dict(zip('cv_loss cv_drop cv_scramble cv_first cv_oas cv_dense'.split(),np.mean(pairs,axis=0))))
 return [[row]]
if __name__=='__main__':launch(train,['forecast'],True)
