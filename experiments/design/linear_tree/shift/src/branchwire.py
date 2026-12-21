"""CPU serialization of fixed-width relay messages, no hardware bandwidth assumptions."""
from branchwindows import *
j=int(sys.argv[1]);t,v,units=read(j);mu,sd,W,Q,l,mn=params(t);P=W@Q;J=np.linalg.inv(P);d=len(l)
gs=[2]*4
info,S=basis_model(l,gs);X=(v-mu)/sd;Y=X.mean(1)@P
rows=[];T=draw(X,16,np.random.default_rng(9400+j)).reshape(-1,8,d)
for method,x in S[:3]:
 M,U,a,c,h,f=codec(l,gs,x);a*=31.75;c*=31.75;h*=31.75
 E=P@M
 for tag in ['i8','i16','f16','f32']:
  dtype=dict(i8=np.int8,i16=np.int16,f16=np.float16,f32=np.float32)[tag]
  def wire(z,scale):
   if tag[0]=='i':
    b=np.iinfo(dtype).max;u=scale*(4 if tag=='i8'else 6)/b
    r=np.rint(z/u).clip(-b,b)
   else:r=z/scale;u=scale
   buf=r.astype(dtype).tobytes();assert len(buf)==z.size*np.dtype(dtype).itemsize
   return np.frombuffer(buf,dtype=dtype).reshape(z.shape)*u
  def run(A,k,real=False):
   v=(A*E.T).sum(-1);u=(v if real else wire(v,a)).reshape(-1,4,2).sum(2)
   z=(u if real else wire(u,c))@U[:,:k]
   return (z if real else wire(z,h[:k]))*f[:k]
  for k in range(1,5):
   Z=run(T,k);R=run(T,k,True)
   def risk(A):
    z=np.zeros_like(Y)[None]+np.pad(A,((0,0),(0,d-k))).reshape(16,len(Y),d)
    return np.mean((z-Y)**2)
   r=risk(Z)
   rows.append(dict(data=['HAR','04','08'][j],method=method,tag=tag,k=k,mse=r,floatmse=risk(R),diff=np.mean((Z-R)**2)*k/d,bytes=(12+k)*np.dtype(dtype).itemsize,us=bench(lambda:run(T[:1],k)@J[:k])))
put('wire'+str(j),rows)
