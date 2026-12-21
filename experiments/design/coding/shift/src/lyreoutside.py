"""Ordered-prefix controls on continuous readings and binary channels."""
from lyrespeed import *
import torch
torch.set_num_threads(1)
def nested(x,y,w,v,seed,weights):
 t=time.perf_counter()
 # Independent optimization for each matching from two common structured starts.
 torch.manual_seed(seed);N=30
 a=x.mean(0);b=x.std(0)
 X=torch.tensor((x-a)/b,dtype=torch.float32);W=torch.tensor((w-a)/b,dtype=torch.float32)
 Y=torch.tensor(y,dtype=torch.float32);A=torch.tensor(weights,dtype=torch.float32)
 ids=torch.tensor([sum(p,())for p in P]).repeat_interleave(2,0)
 knots=torch.quantile(X,torch.arange(1,8)/8,dim=0).T
 def feats(r):return torch.cat([torch.ones_like(r[:,:,None]),r[:,:,None],(r[:,:,None]-knots).relu()],2)
 H=feats(X);J=feats(W)
 c=.12*torch.randn(N,6,9);c[:,:,1]+=3
 c[::2,:,0]-=3*knots[:,1];c[1::2,:,0]-=3*knots[:,5]
 r=torch.randn(N,3,4);r[::2]+=torch.tensor([-2.,-2,-2,2]);r[1::2]+=torch.tensor([-2.,2,2,2])
 z=torch.randn(N,8,8)+torch.eye(8)*3
 pars=[p.requires_grad_()for p in [c,r,z]]
 opt=torch.optim.Adam(pars,lr=.12)
 def apply(U,hard):
  prob=lambda x:(x>0).float()if hard else x.sigmoid()
  u=prob(torch.einsum('bih,nih->nbi',U,c))
  base=u
  u=u.gather(-1,ids[:,None,:].expand_as(u))
  a,b=u[:,:,::2],u[:,:,1::2]
  g=prob(r);s=g[:,:,0][:,None,:]+a*(g[:,:,1*2]-g[:,:,0])[:,None,:]+b*(g[:,:,1]-g[:,:,0])[:,None,:]+a*b*(g[:,:,3]-g[:,:,2]-g[:,:,1]+g[:,:,0])[:,None,:]
  if hard:
   L=(s@torch.tensor([4.,2.,1.])).long()
   return torch.cat([z.argmax(2).gather(1,L)[:,:,None],L[:,:,None],base.long()],2)
  q=torch.stack([1-s,s],3)
  q=(q[:,:,0,:,None,None]*q[:,:,1,None,:,None]*q[:,:,2,None,None,:]).flatten(2)
  return q@z.softmax(-1)
 for epoch in range(160):
  j=torch.randint(len(x),(384,));T=apply(H[j],False)
  loss=0
  for k in range(3):
   p=T.reshape(N,len(j),2**(k+1),-1).sum(-1).transpose(1,2)
   m=p@Y[j]
   loss=loss-A[k]*(m.square().sum(-1)/p.sum(-1).clamp_min(1e-12)).sum()/len(j)
  opt.zero_grad(set_to_none=True);loss.backward();opt.step()
 with torch.no_grad():
  s=torch.cat([apply(L,True)for L in H.split(1024)],1).numpy()
  j=apply(J,True).numpy()
 S,T=s,j;s=s[:,:,0];j=j[:,:,0]
 fit=[estimate(u,vv,y,v)for u,vv in zip(s,j)]
 idx=max(range(N),key=lambda i:fit[i][0]@weights)
 with torch.no_grad():
  return fit[idx],S[idx],T[idx],time.perf_counter()-t


from lyrepolish import reorder
def collector(lib,s,t,y,v):
 # 8 fixed relay tuples, no upstream optimization.
 G=np.zeros((1,8,8));T=np.zeros((len(y),8));T[:,0]=1;T[:,1:1+y.shape[1]]=y
 np.add.at(G[0],s,T/len(y))
 D=np.zeros(3);I=np.full((3,9),-1,np.int32);S=np.zeros((3,3))
 for f in (0,1):assert lib.design(1,*(ct.c_void_p(z.ctypes.data)for z in (G,D,I,S)),f,0)==0
 idx=I[1,1:];a,b=estimate(idx[s],idx[t],y,v)
 assert abs(a.sum()-S[1].sum())<1e-8
 return a,b
def full(lib,s,t,y,v):
 Y=np.zeros((len(y),7));Y[:,:y.shape[1]]=y;Y[:,6]=y[:,0]
 B=relaybook('low')[0]
 D,I,S,_=run(lib,sufficient(1-s,Y),B,[0,1])
 idx=I[0,1]
 l,L=lookup(idx[0],idx[1:],'low')
 assert (l==0).all()
 tr,te=estimate(L[s@(1<<np.arange(5,-1,-1))],L[t@(1<<np.arange(5,-1,-1))],y,v)
 assert abs(tr.sum()-S[0,1].sum())<1e-8
 return tr,te

def panel(d):
 r=list(csv.DictReader(open('results/shift/lyre-new0.csv')))[d]
 b=Path('private/lyre/outside%d.zip'%d).read_bytes()
 assert hashlib.sha256(b).hexdigest()==r['digest']
 raw=zipfile.ZipFile(io.BytesIO(b)).read(r['file'])
 assert hashlib.sha256(raw).hexdigest()==r['raw']
 rows=raw.decode('latin-1').splitlines()[1:]
 if d==0:rows=rows[5::6]
 cols=[[1,2,4,5,11,12],[3,6,8,10,11,12],[2,3,5,6,7,8]][d]
 def get(row):
  parts=row.split([',',';',None][d])
  try:return [float(parts[i].replace(',','.'))for i in cols]
  except (IndexError,ValueError):return [np.nan]*6
 X=np.array([get(row)for row in rows])
 while not np.isfinite(X[-1]).any():X=X[:-1]
 if d==0:X[X==-9999]=np.nan
 if d==1:X[X==-200]=np.nan
 def pairs(a):
  ok=np.isfinite(a).all(1);keep=ok[:-3]&ok[3:]
  return a[:-3][keep],a[3:][keep]
 x,y=pairs(X[:int(.7*len(X))]);w,v=pairs(X[int(.8*len(X)):])
 mx,sd=y.mean(0),y.std(0);assert sd.min()>0 and min(len(x),len(w))>100
 y=(y-mx)/sd;v=(v-mx)/sd
 scale=y.sum(1).std()
 return x,np.column_stack([y/np.sqrt(6),y.sum(1)/scale]),w,np.column_stack([v/np.sqrt(6),v.sum(1)/scale])
if __name__=='__main__':
 j,n=map(int,sys.argv[1:3]);lib=bind(sys.argv[3]);out=[]
 for unit in range(j,30,n):
  d,h,rep=unit//10,(unit//5)%2,unit%5
  x,Y,w,V=panel(d)
  col=slice(0,6)if h==0 else slice(6,7);y=Y[:,col];v=V[:,col]
  for name,weights in [('uniform',[1/3]*3),('geometric',[.5,.25,.25]),('last',[0.,0.,1.])]:
   seed=927000+100*d+10*h+rep
   native,S,T,sec=nested(x,y,w,v,seed,weights)
   prev=-1.
   for stage in ['native','order','collector','full']:
    t=time.perf_counter()
    if stage=='native':(a,b)=native
    elif stage=='order':a,b=reorder(S[:,0],T[:,0],y,v)
    elif stage=='collector':a,b=collector(lib,S[:,1],T[:,1],y,v)
    else:a,b=full(lib,S[:,2:],T[:,2:],y,v)
    elapsed=time.perf_counter()-t
    assert a.mean()>=prev-1.e-8
    if stage=='order':assert abs(b[2]-native[1][2])<1e-9
    prev=a.mean()
    out.append(dict(panel=d,h=h,rep=rep,seed=seed,fit=len(x),test=len(w),method=name,stage=stage,train=a.mean(),l1=b[0],l2=b[1],l3=b[2],sec=sec if stage=='native'else elapsed))
  print(d,h,rep,len(x),len(w),flush=True)
 put('outside'+str(j),out)
