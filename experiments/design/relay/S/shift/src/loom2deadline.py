from loom2pipe import *
from scipy.optimize import minimize_scalar
WIDE=32
def realize(h,t):
 # h is ordered wide optimum. Extract diagonal common energy c, narrow tail b, wide tail d.
 s=len(h);eps=1.e-7;P=np.zeros(s)
 def take(b,limit):
  w=np.zeros(s);left=b
  for j in range(1,s):
   r=min(left,h[j]);w[j]=r;left-=r
   if left<eps:break
  assert left<eps and np.sum(w>eps)<=limit
  return w
 if t==B:return h.copy(),np.zeros(s),np.zeros(s)
 if h[0]>=t-eps:P[0]=t
 elif t>=s:
  P=h-take(B-t,B-t)
 else:
  P=take(t-h[0],t-1);P[0]=h[0]
 d=(h-P).clip(min=0);b=np.zeros(s);b[0]=B-t
 for X,n in [(P,t),(d,B-t),(b,B-t)]:
  assert abs(X.sum()-n)<eps and np.sum(X>eps)<=n and min(X)>-eps,(t,h,X)
 return P,b,d
def matrix(x):
 ix=np.where(x>1.e-8)[0];n=round(x.sum())
 F=np.zeros((n,len(x)))
 if n:F[:,ix]=unit(x[ix],n)
 return F
def frontier(l,v,p,t):
 k=WIDE;ones=np.ones(k);e=energy(l,v,B,ones)
 a=l[0]
 def prof(r):
  z=v/l[1:k];level=np.min((B-r+z.cumsum())/np.arange(1,k));h=np.r_[r,np.maximum(0,level-z)]
  return h
 def total(h):
  h1=min(B,h[0]+B-t)
  return p*value(l,v,h,ones)+(1-p)*a*a*h1/(v+a*h1)
 if t<=e[0]:h=e
 else:
  res=minimize_scalar(lambda x:-total(prof(x)),bounds=(e[0],t),method='bounded',options={'xatol':1.e-10})
  h=max([e,prof(t),prof(res.x)],key=total)
 assert np.max(np.diff(h))<1.e-6
 return h,total(h)
def last(l,v,h,r):
 return ((l[:len(h)]/(v+l[:len(h)]*h))[:,None]*r.T)
def schedules(tag):
 tr=loadimg(tag,'train');te=loadimg(tag,'t10k');mu=tr.mean(0)
 size=length(bitmap(tr));cap=128+int(np.median(size));p=np.mean(size+128<=cap)
 x=tr-mu;S=x.T@x/len(tr);del x,tr
 l,U=np.linalg.eigh(S);l=l[::-1];v=l[0];U=U[:,::-1][:,:WIDE];a=l[:WIDE]
 X=te-mu;D=len(mu)
 P=np.mean((X@U)**2,0);base=np.mean(X*X)
 def test(h,k):
  val=(P*(1-(v/(v+h*a))**2)-v*h*(a/(v+a*h))**2)[:k]
  return base-val.sum()/D
 oracle=energy(l,v,B,np.ones(WIDE));end=int(np.floor(oracle[0]))
 picks=list(dict.fromkeys([0,end,32,64]))
 data={};rows=[]
 for t in range(B+1):
  h,val=frontier(l,v,p,t)
  if t==B:assert np.max(abs(h-energy(l,v,B,np.r_[1.,np.full(31,p)])))<2.e-5
  r=test(h,WIDE);m1=min(B,h[0]+B-t);one=np.zeros(WIDE);one[0]=m1
  score=p*r+(1-p)*test(one,1)
  # Naive prefix: use the first t full-width rows, then all first direction if narrow.
  A0=matrix(oracle)
  C0=A0[:t].T@A0[:t];C0[0,0]+=B-t
  Z=np.diag(a)-np.linalg.inv(np.diag(1/a)+C0/v)
  naive=p*value(l,v,oracle,np.ones(WIDE))+(1-p)*np.linalg.eigvalsh(Z)[-1]
  c,b,d=realize(h,t)
  A=matrix(c);Ab=matrix(b);Ad=matrix(d)
  assert np.max(abs(np.vstack((A,Ad)).T@np.vstack((A,Ad))-np.diag(h)))<1.e-7
  f=np.vstack([A,Ab]);g=np.vstack([A,Ad]);u1=last(l,v,c+b,f)[:1];u2=last(l,v,h,g)
  assert abs((c+b)[0]-m1)<1.e-6
  rows.append(dict(kind=tag,t=t,wide_share=p,train=val,naive=naive,max_shared=end,first=h[0],a=m1,mse=score,one=test(one,1),wide=r))
  if t in picks:
   data[t]=tuple(np.ascontiguousarray(z) for z in [A@U.T,Ab@U.T,Ad@U.T,u1,u2])
 for row in rows:
  row['retained']=(rows[-1]['mse']-row['mse'])/(rows[-1]['mse']-rows[0]['mse'])
  row['train_retained']=(row['train']-rows[-1]['train'])/(rows[0]['train']-rows[-1]['train'])
 return rows,data,X,bitmap(te),cap,U,v
def bench(tag,index):
 rows,M,X,bm,cap,U,v=schedules(tag)
 rng=np.random.default_rng(771076+index)
 n=2048;warm=48;jobs=[];inputs=[];draws=6
 for rep in range(draws):
  inputs.append((rng.permutation(len(X))[:warm+n],rng.permutation(len(X))[:warm+n],rng.normal(0,np.sqrt(v),(warm+n,B))))
  for t in rng.permutation(list(M)):
   jobs.append((rep,t))
 ctx=mp.get_context('fork')
 tx,rx=socket.socketpair();writer,reader=socket.socketpair()
 def acquire():
  for rep,t in jobs:
   ids,aux,eps=inputs[rep];F,F1,F2,W1,W2=M[t]
   for j,i in enumerate(ids):
    exactread(rx,1);z=eps[j].copy()
    if t:z[:t]+=F@X[i]
    k=exactread(rx,1)[0]
    if t<B:z[t:]+=(F1 if k==1 else F2)@X[i]
    rx.sendall(((W1 if k==1 else W2)@z).astype('<f4').tobytes())
 def deliver():
  for rep,t in jobs:
   for i in inputs[rep][0]:
    m,k=struct.unpack('<HB',exactread(reader,3));body=exactread(reader,m+k*4)
    assert len(zlib.decompress(body[:m]))==bm.shape[1]
    out=U[:,:k]@np.frombuffer(body[m:],dtype='<f4')
    loss=np.mean((X[i]-out)**2)
    reader.sendall(struct.pack('<d',loss))
 for s in [tx,rx,writer,reader]:s.settimeout(30.)
 f=ctx.Process(target=acquire);g=ctx.Process(target=deliver);f.start();g.start();out=[]
 try:
  fallback=np.mean(X**2,axis=1)
  for order,(rep,t)in enumerate(jobs):
   ids,aux,_=inputs[rep];dt=[];risk=[];sizes=[];flags=[]
   for j,i in enumerate(ids):
    begin=clock();tx.sendall(b'.')
    b=zlib.compress(bm[aux[j]],6);m=len(b);k=32 if m+128<=cap else 1
    tx.sendall(bytes([k]))
    packet=struct.pack('<HB',m,k)+b+exactread(tx,k*4);writer.sendall(packet)
    r=struct.unpack('<d',exactread(writer,8))[0];e=clock()
    if j>=warm:
     dt.append(1.e6*(e-begin));risk.append(r);sizes.append(len(packet));flags.append(k==32)
   for limit in [75,100,125,150,200]:
    miss=np.array(dt)>limit
    out.append(dict(kind=tag,rep=rep,t=t,order=order,n=n,us=np.mean(dt),median=np.median(dt),p95=np.percentile(dt,95),mse=np.mean(risk),wide=np.mean(flags),frame=np.mean(sizes),deadline=limit,late=miss.mean(),risk=np.where(miss,fallback[ids[warm:]],risk).mean()))
  f.join(15);g.join(15);assert f.exitcode==g.exitcode==0
 finally:
  for child in (f,g):
   if child.is_alive():child.terminate();child.join()
 return rows,out
if __name__=='__main__':
 i=int(sys.argv[1]);tag=['mnist','fashion','kmnist','cifar'][i]
 a,b=bench(tag,i);save('deadline'+str(i),b)
