from whisperbase import *
from whisperpop import serial
def load(j):
 xs=[];ys=[];sets=[];people=[]
 for s in ['rd','sf']:
  for u in range(1 if s=='rd'else 9,18):
   p=Path('private/field')/(s+'%02d.npy'%u)
   if not p.exists():continue
   a=np.load(p);m=len(a);assert a.shape[1:]==(25,9,3)
   xs.append(np.delete(a[:,:20],j,axis=2).transpose(0,2,1,3).reshape(m,8,60))
   ys.append(a[:,20:,j].reshape(m,15))
   sets.extend((['tr']if u<=8 else [s])*m);people.extend([u]*m)
 sets=np.array(sets);people=np.array(people);b=sets=='tr'
 def scale(x):
  q=np.concatenate(x).astype(float)
  return (q-q[b].mean(0))/np.maximum(q[b].std(0),1e-7)
 return scale(xs),scale(ys),sets,people
def linear(x,y,reg=.03):
 return np.linalg.solve(x.T@x+reg*len(y)*np.eye(x.shape[1]),x.T@y)
def log(rows,j,seed,n,k,z,y,sets,people,sec,us,count):
 for s in ['rd','sf']:
  e=sets==s
  for u in np.unique(people[e]):
   ids=e&(people==u);base=np.mean(y[ids]**2);mse=np.mean((z[ids]-y[ids])**2)
   rows.append(dict(job=j,seed=seed,method=n,k=k,test=s,person=u,n=ids.sum(),mse=mse,base=base,gain=base-mse,sec=sec,us=us,bits=count))
def micro(fn,r=150):
 a=[]
 for _ in range(4):
  t=time.perf_counter()
  for j in range(r):fn()
  a.append((time.perf_counter()-t)*1e6/r)
 return np.median(a[1:])
def nearest(x,c):
 return np.argmin((c*c).sum(1)-2*x@c.T,axis=1)
def fastkm(x,rng):
 # squared-error codebooks, deterministic for fixed seed
 best=np.inf
 for _ in range(4):
  c=x[rng.choice(len(x),4,replace=False)]
  for z in range(32):
   ids=nearest(x,c)
   cnt=np.bincount(ids,minlength=4)
   C=np.stack([np.bincount(ids,weights=v,minlength=4)for v in x.T],axis=1)/np.maximum(1,cnt[:,None])
   if np.allclose(c,C,rtol=0,atol=1.e-6):break
   c=C
  val=np.mean((x-c[nearest(x,c)])**2)
  if val<best:best=val;cent=c.copy()
 return cent
def basis(y):return np.linalg.eigh(y.T@y)[1][:,::-1]
def leaf_fit(x,y,sets,people):
 b=sets=='tr'
 W=[];H=[]
 for i in range(8):
  a=x[:,i];A=linear(a[b],y[b]);h=a@A
  for p in range(1,9):
   f=b&(people!=p);q=b&(people==p)
   h[q]=a[q]@linear(a[f],y[f])
  W.append(A);H.append(h)
 return np.array(W),np.stack(H,1)
def counts(ix,y,n):
 return np.bincount(ix,minlength=n),np.stack([np.bincount(ix,weights=v,minlength=n)for v in y.T],1)
def learned(ix,y,n,shrink):
 c,z=counts(ix,y,n)
 return c,z/(c[:,None]+shrink)
def codebook(x,y,sets,f,features,rng,kind='post'):
 b=sets=='tr';T=y[b]
 V=np.stack([fastkm(a[b],rng)for a in features.transpose(1,0,2)])
 lbl=np.stack([nearest(features[:,i],V[i])for i in range(8)],axis=1)
 pair=lbl[:,::2]*4+lbl[:,1::2];tables=[]
 for i in range(4):
  q=pair[b,i];m,z=learned(q,T,16,6)
  if kind=='mean':
   g=np.arange(16);z=.5*(V[2*i,g//4]+V[2*i+1,g%4])
  if kind=='raw':
   g=np.arange(16);z=np.column_stack([V[2*i,g//4],V[2*i+1,g%4]])
  r=serial(z,m);tables.append(r)
 table=np.stack(tables)
 ids=key(table[np.arange(4),pair])
 cnt,u=learned(ids[b],T,256,10)
 eye=np.eye(4)
 def design(l):return np.column_stack([eye[l//(4**i)%4] for i in range(4)]+[np.ones(len(l))])
 A=design(ids[b]);B=linear(A,T,.002)
 prior=design(np.arange(256))@B
 u=(u*(cnt[:,None]+10)+10*prior)/(cnt[:,None]+10)
 z,digits=roots(u,cnt,rng,12)
 inactive=cnt==0
 if inactive.any():
  # assign unseen inputs to a valid full code sequence using a fitted additive prediction
  near=np.flatnonzero(~inactive)[np.argmin(((prior[inactive,None]-u[None,~inactive])**2).sum(-1),axis=1)]
  z[:,inactive]=z[:,near];digits[:,inactive]=digits[:,near]
 def run():
  v=np.einsum('ij,ijk->ik',x[-1],f)
  lab=np.argmin((V*V).sum(2)-2*np.einsum('id,ijd->ij',v,V),axis=1)
  return z[:,int(table[np.arange(4),4*lab[::2]+lab[1::2]]@np.array([64,16,4,1]))]
 assert np.array_equal(run(),z[:,ids[-1]])
 return z[:,ids],run
