"""All-sensor upper benchmark, bounds and paired packet width cost curves."""
from fieldlib import *
i=int(sys.argv[1]);P=Panel(i);I=str(i)
fits=list(csv.DictReader(open(res/('field-fit'+I+'.csv'))))
groups=[int(r['mask']) for r in fits if r['name']=='bit' and r['k']=='1']
G=[P.all]+groups
L=np.linalg.cholesky(P.R+ridge*np.eye(len(P.R)))
T=np.linalg.solve(L,P.D)
tests=list(P.tests());curves=[];err=[];verify=[]
for m in G:
 y=P.yc[m]
 U,s,V=np.linalg.svd(T[:,y],full_matrices=False)
 E=np.linalg.solve(L.T,U[:,:24]);O=U[:,:24].T@T[:,y]
 d=4*np.sqrt(P.w@(P.X@E)**2)/127
 ks=list(range(1,25)) if m==P.all else [1,6]
 for k in ks:
  curves.append(dict(group=m,k=k,gain=(s[:k]@s[:k])/P.unit))
 for src,u,X,Y in tests:
  z,_=encode(X,E,d,len(d));f=X@E
  for k in ks:
   loss=lambda v:np.mean((v[:,:k]@O[:k]-Y[:,y])**2)*len(y)/P.unit
   err.append(dict(group=m,k=k,src=src,id=u,int8=loss(z),f64=loss(f)))
# Interleave both streams with both pairs. Reproduce quantized activations including their integer bytes.
for src,u,X,Y in tests:
 packets=[]
 for r in fits:
  if r['name']!='bit' or r['k']!='6':continue
  m,a=int(r['mask']),int(r['pair']);E,O,d=P.packet(a,m)
  q=np.rint(X[:,P.xc[a]]@E/d).clip(-127,127).astype(np.int8)
  packets.append((q,d,O,m))
 wire=np.stack([p[0]for p in packets],axis=2).reshape(len(X),12)
 for k in widths:
  block=wire[:,:2*k].copy().tobytes()
  assert len(block)==len(X)*k*2
  received=np.frombuffer(block,dtype=np.int8).reshape(len(X),k,2)
  mse=0
  for j,(q,d,O,m)in enumerate(packets):
   assert np.array_equal(q[:,:k],received[:,:,j])
   mse+=np.mean(((received[:,:,j]*d[:k])@O[:k]-Y[:,P.yc[m]])**2)*len(P.names[m])/P.n
  verify.append(dict(src=src,id=u,k=k,bytes=len(block)//len(X),int8=mse))
table('rank'+I,curves);table('curve'+I,err);table('replay'+I,verify)
