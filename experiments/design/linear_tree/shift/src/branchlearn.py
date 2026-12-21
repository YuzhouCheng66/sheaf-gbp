from branchwindows import *
import torch
from torch import nn
torch.set_num_threads(1);torch.set_num_interop_threads(1)
i=int(sys.argv[1]);j=i%3;seed=51+i//3;gs=[2]*4
name=['HAR','04','08'][j]
t,v,units=read(j);mu,sd,W,Q,l,mn=params(t);P=W@Q;J=np.linalg.inv(P);d=len(l)
info,settings=basis_model(l,gs);o=np.fromstring(info['oracle'],sep=' ')/d
def tt(x):return torch.as_tensor(np.array(x,dtype=np.float32))
def quant(u):
 z=u.clamp(-4.,4.)
 return z+(torch.round(z*31.75)/31.75-z).detach()
# Each pair shares a local orientation but parameters are independent among relays.
class Map(nn.Module):
 def __init__(self,A,res):
  super().__init__();self.A=nn.Parameter(tt(A));g,b,a=A.shape
  if res:
   self.U=nn.Parameter(torch.randn(g,b,16)/np.sqrt(b))
   self.c=nn.Parameter(torch.zeros((g,1,16)))
   self.V=nn.Parameter(torch.zeros((g,16,a)))
 def forward(self,X):
  T=X.transpose(0,1)
  y=T@self.A
  if hasattr(self,'U'):y=y+torch.nn.functional.silu(T@self.U+self.c)@self.V
  return y.transpose(0,1)
class Model(nn.Module):
 def __init__(self,m):
  super().__init__();res=m!='linear'
  M,U,a,c,h,f=codec(l,gs,settings[2 if m in ['axis','random']else 0][1])
  a*=31.75;c*=31.75;h*=31.75
  if m=='random':
   M=np.linalg.qr(np.random.default_rng(seed).normal(size=(d,4)))[0].repeat(2,axis=1)
   a=np.sqrt(1+(l[:,None]*M**2).sum(0))
   c=np.sqrt(2+4*(l[:,None]*M[:,::2]**2).sum(0));U=np.eye(4);h=c.copy()
   H=M[:,::2]
   B=np.linalg.solve(2*np.eye(4)+4*(H.T*l)@H,2*H.T*l)*c[:,None]
  else:B=(np.eye(4,d)*(h*f)[:,None])
  self.leaves=Map(((P@M)/a).T[:,:,None],res)
  self.relays=Map((a.reshape(4,2)/c[:,None])[:,:,None],res)
  self.root=Map((U*c[:,None]/h)[None],res)
  self.dec=Map(np.repeat(B[None],4,axis=0),res)
  self.register_buffer('mask',tt(np.tril(np.ones((4,4)))))
 def forward(self,x):
  z=quant(self.leaves(x));z=quant(self.relays(z.reshape(-1,4,2)))
  z=quant(self.root(z.reshape(-1,1,4)))
  return self.dec(z*self.mask)
X=(t-mu)/sd;V=(v-mu)/sd
T=tt(X.mean(1)@P);Y=V.mean(1)@P
test=tt(draw(V,16,np.random.default_rng(9400+j)).reshape(-1,8,d))
rows=[];details=[]
for method in ['linear','random','axis','robust']:
 torch.manual_seed(seed);rng=np.random.default_rng(seed)
 net=Model(method)
 opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=1.e-5)
 sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,1600,eta_min=.0001)
 scale=tt(1/o)
 start=perf_counter()
 for step in range(1600):
  ix=rng.integers(len(X),size=192)
  u=tt(X[ix[:,None],rng.integers(X.shape[1],size=(len(ix),8))])
  opt.zero_grad()
  pred=net(u);loss=((pred-T[ix,None])**2).mean((0,2))
  (loss*scale).mean().backward();opt.step();sch.step()
  assert torch.isfinite(loss).all()
 dt=perf_counter()-start
 with torch.no_grad():
  pred=torch.cat([net(x)for x in test.split(512)]).numpy().reshape(16,len(Y),4,d)
  us=bench(lambda:net(test[:1]))
  err=pred-Y[None,:,None,:];li=(err**2).mean((0,3));lu=((err@J)**2).mean((0,3))
 for k in range(4):
  meta=dict(data=name,seed=seed,name=method,k=k+1)
  rows.append(dict(**meta,base=np.mean(Y**2),gain=np.mean(Y**2)-li[:,k].mean(),mse=li[:,k].mean(),raw=lu[:,k].mean(),params=sum(p.numel() for p in net.parameters()),secs=dt,us=us))
  for u in np.unique(units):
   details.append(dict(**meta,unit=u,n=sum(units==u),mse=li[units==u,k].mean(),raw=lu[units==u,k].mean()))
put('learn'+str(i),rows);put('per'+str(i),details)
