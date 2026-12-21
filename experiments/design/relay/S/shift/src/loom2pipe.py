from loom2validate2 import *
import socket,struct,zlib,multiprocessing as mp
import gc
def exactread(s,n):
 data=s.recv(n,socket.MSG_WAITALL)
 if len(data)!=n:raise EOFError(len(data),n)
 return data
def bitmap(y):return np.packbits(y>.5,axis=1)
def length(A):return np.fromiter((len(zlib.compress(x,6))for x in A),dtype=int)
B=64
def cameras(l,v,U,prob):
 a=l[:64]
 plans={}
 for z,w in [('narrow',np.r_[1.,np.zeros(63)]),('wide',np.r_[np.ones(32),np.zeros(32)]),('shared',np.r_[1.,np.full(31,prob),np.zeros(32)])]:
  h=energy(l,v,B,w);A=unit(h,B);F=A@U[:,:B].T;Q=(a/(v+a*h))[:,None]*A.T
  plans[z]=(F,Q)
 return plans
def key(policy,k):return 'shared'if policy=='static'else ('narrow'if k==1 else 'wide')
def conditional(Z,mu0,A,v,k):
 mu=Z.mean(0);x=Z-mu
 S=x.T@x/len(x);C=A@S;K=C@A.T+v*np.eye(B)
 W=np.linalg.solve(K,C)
 # Orthogonal output projection by a thin SVD on whitened covariance.
 q=np.linalg.svd(np.linalg.solve(np.linalg.cholesky(K),C),full_matrices=False)[2][:k].T
 return W@q,q,mu
def expected(X,mask,A,W,Q,m,v):
 # W is B by k, Q is D by k
 y=X[mask]-m;z=(y@A.T@W)
 return np.sum(y*y,1)-2*np.sum((y@Q)*z,1)+np.sum(z*z,1)+v*np.sum(W*W)
def reweight(tag,tr,te,l,U,mu,plans,flag,tflag,v,mode):
 rows=[];D=len(mu)
 for label in ['static','preview']:
  for conditional_fit in ([0,1]if mode=='coupled'else [0]):
   pred=np.zeros(len(te))
   for k in [1,32]:
    A,w=plans[key(label,k)]
    W,Q,m=(conditional(tr[tflag==(k==32)],mu,A,v,k) if conditional_fit else(w[:k].T,U[:,:k],mu))
    r=flag==(k==32)
    pred[r]=expected(te,r,A,W,Q,m,v)
   rows.append(dict(kind=tag,mode=mode,policy=label,conditioned=conditional_fit,mse=pred.mean()/D,share=flag.mean()))
 return rows
def run(tag,seed):
 tr=loadimg(tag,'train');te=loadimg(tag,'t10k');mu=tr.mean(0)
 size=length(bitmap(tr));cap=128+int(np.median(size));tflag=(size+128<=cap)
 x=tr-mu;l,U=np.linalg.eigh(x.T@x/len(x));del x
 l=l[::-1];U=U[:,::-1];v=l[0];p=tflag.mean()
 assert .05<p<.95
 M=cameras(l,v,U,p)
 bm=bitmap(te);t=length(bm)
 rng=np.random.default_rng(92010+seed);idx=rng.permutation(len(te))
 order=rng.permutation(len(te))
 schedules={'independent':idx,'coupled':np.arange(len(te))}
 frozen=[]
 for mode,ix in schedules.items():
  frozen+=reweight(tag,tr,te,l,U,mu,M,t[ix]+128<=cap,tflag,v,mode)
 del tr
 n=2048;warm=48;steps=3
 samples=order[:n+warm]
 jobs=[]
 for rep in range(steps):
  for mode in schedules:
   for policy in (['static','preview']if (rep+seed)%2==0 else ['preview','static']):
    jobs.append((rep,mode,policy))
 eps=rng.normal(0,np.sqrt(v),(steps,n+warm,64))
 X=te-mu
 ctx=mp.get_context('fork')
 tx,rx=socket.socketpair();writer,reader=socket.socketpair()
 def acquire():
  for rep,mode,policy in jobs:
   for j,i in enumerate(samples):
    exactread(rx,1)
    if policy=='static':
     A,W=M['shared'];z=A@X[i]+eps[rep,j]
     k=exactread(rx,1)[0]
    else:
     k=exactread(rx,1)[0]
     A,W=M[key(policy,k)];z=A@X[i]+eps[rep,j]
    rx.sendall((W[:k]@z).astype('<f4').tobytes())
 def deliver():
  # Only the optional coordinate vector goes to the reconstruction routine.
  for rep,mode,policy in jobs:
   for j,i in enumerate(samples):
    m,k=struct.unpack('<HB',exactread(reader,3))
    body=exactread(reader,m+k*4)
    assert len(zlib.decompress(body[:m]))==bm.shape[1]
    out=U[:,:k]@np.frombuffer(body[m:],dtype='<f4')
    loss=np.mean((X[i]-out)**2)
    reader.sendall(struct.pack('<d',loss))
 for s in [tx,rx,writer,reader]:s.settimeout(30.)
 f=ctx.Process(target=acquire);g=ctx.Process(target=deliver);f.start();g.start()
 rows=[]
 try:
  for rep,mode,policy in jobs:
   wall=[];risk=[];bytes_=[];over=[];high=[];wait=[]
   for j,i in enumerate(samples):
    start=clock();tx.sendall(b'.')
    payload=zlib.compress(bm[schedules[mode][i]],6);m=len(payload)
    k=32 if m+128<=cap else 1
    tx.sendall(bytes([k]));tri=clock()
    packet=struct.pack('<HB',m,k)+payload+exactread(tx,k*4)
    writer.sendall(packet)
    r=struct.unpack('<d',exactread(writer,8))[0];e=clock()
    if j>=warm:
     wall.append(1.e6*(e-start));wait.append(1.e6*(tri-start));risk.append(r);bytes_.append(len(packet));over.append(max(0,m+4*k-cap));high.append(k==32)
   rows.append(dict(kind=tag,rep=rep,mode=mode,policy=policy,n=n,train_share=p,wide=np.mean(high),mse=np.mean(risk),us=np.mean(wall),median=np.median(wall),p95=np.percentile(wall,95),decision=np.mean(wait),bytes=np.mean(bytes_),control=1,handshake=1,ack=8,cap=cap,overflow=np.mean(np.array(over)>0),extra=np.mean(over)))
  f.join(15);g.join(15);assert f.exitcode==g.exitcode==0
 finally:
  for child in (f,g):
   if child.is_alive():child.terminate();child.join()
 return rows,frozen
if __name__=='__main__':
 i=int(sys.argv[1]);rows,fit=run(['mnist','fashion','kmnist','cifar'][i],i);save('ipc'+str(i),rows);save('jointlaw'+str(i),fit)
