from whispercrossbase import *
import whispercrossbase as wb
import torch
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(1);torch.set_num_interop_threads(1)
sh,n=map(int,sys.argv[1:]);rows=[];aux=[]
def tensor(x):return torch.as_tensor(x,dtype=torch.float32)
class Gates(nn.Module):
 def __init__(self):
  super().__init__()
  self.U=nn.Parameter(torch.randn(8,60,24)/np.sqrt(60))
  self.V=nn.Parameter(torch.randn(8,24,4)/np.sqrt(24))
  self.b=nn.Parameter(torch.zeros(8,1,24));self.c=nn.Parameter(torch.zeros(8,1,4))
  self.M=nn.Parameter(torch.randn(4,16,4)*.6)
  self.D=nn.Parameter(torch.randn(256,15)*.1)
 def forward(self,x,temp,mode):
  def weights(l):
   p=torch.softmax(l/temp,-1)
   if mode=='ste' or mode=='hard':
    q=F.one_hot(l.argmax(-1),4).float()
    return p+(q-p).detach()
   return p
  e=F.silu(x.transpose(0,1)@self.U+self.b)@self.V+self.c
  v=weights(e).transpose(0,1)
  q=(v[:,::2,:,None]*v[:,1::2,None,:]).reshape(-1,4,16)
  w=(q.transpose(0,1)@weights(self.M)).transpose(0,1)
  if wb.active==5:
   w=torch.cat([w[:,:2],v[:,4:5],torch.zeros_like(w[:,3:])],1)
   w[:,3,0]=1.
  else:
   w=torch.cat([w[:,:2],torch.zeros_like(w[:,2:])],1)
   w[:,2:,0]=1.
  xy=(w[:,::2,:,None]*w[:,1::2,None,:]).reshape(-1,2,16)
  return (xy[:,0,:,None]*xy[:,1,None,:]).reshape(-1,256)
 def cost(self,x,y,temp,mode):
  p=self(x,temp,mode)
  if mode=='soft':return (p@self.D-y).square().mean()
  return (y.square().sum(1)+p@self.D.square().sum(1)-2*((p@self.D)*y).sum(1)).mean()/y.shape[1]
def endhead(ids,t,train,rng):
 cnt,mu=counts(ids[train],t[train],256)
 def design(l):
  return np.column_stack([np.eye(4)[l//(4**i)%4]for i in range(4)]+[np.ones(len(l))])
 prior=design(np.arange(256))@linear(design(ids[train]),t[train],.002)
 v=(mu+10*prior)/(cnt[:,None]+10)
 z,dig=roots(v,cnt,rng,12);a=cnt==0
 if a.any():
  near=np.flatnonzero(~a)[np.argmin(((v[a,None]-v[None,~a])**2).sum(-1),axis=1)]
  z[:,a]=z[:,near];dig[:,a]=dig[:,near]
 return z,dig
def fit(j,s,x,y,sets,people,mode,X,Y,train):
 torch.manual_seed(s);rng=np.random.default_rng(s)
 t=time.perf_counter();net=Gates()
 opt=torch.optim.AdamW(net.parameters(),lr=.012,weight_decay=.003)
 step=1050;sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,step,eta_min=.001)
 for it in range(step):
  ix=rng.choice(train,192)
  opt.zero_grad(set_to_none=True)
  temp=.75*(.15/.75)**(it/step)
  loss=net.cost(X[ix],Y[ix],temp,mode)
  loss.backward()
  nn.utils.clip_grad_norm_(net.parameters(),1.)
  opt.step();sched.step()
 with torch.no_grad():
  ids=torch.cat([net(a,1.,'hard').argmax(1)for a in X.split(512)]).numpy()
  W,V,b,c,M,D=[p.detach().numpy()for p in [net.U,net.V,net.b,net.c,net.M,net.D]]
  A=M.argmax(-1)
  A[2:]=0
  if wb.active==5:A[2]=np.arange(16)//4
  z,dig=endhead(ids,y,sets=='tr',np.random.default_rng(597+s))
  sec=time.perf_counter()-t
  def query(a):
   h=a[:,None,:].astype(np.float32)@W+b;h=h/(1+np.exp(-h))
   leaf=(h@V+c).reshape(8,4).argmax(1)
   return z[:,int(A[np.arange(4),4*leaf[::2]+leaf[1::2]]@np.array([64,16,4,1]))]
  assert np.allclose(query(x[-1]),z[:,ids[-1]])
  us=micro(lambda:query(x[-1]))
  for k in range(1,5):log(rows,j,s,mode,k,z[k-1,ids],y,sets,people,sec,us,2*(wb.active+wb.folds+k))
  for test in ['tr',wb.src]:
   a=sets==test
   aux.append(dict(job=j,seed=s,mode=mode,test=test,mse=np.mean((D[ids[a]]-y[a])**2),full=np.mean((z[3,ids[a]]-y[a])**2),n=len(np.unique(ids[a])),params=sum(p.numel()for p in net.parameters())))
for job in range(sh,33,n):
 j=job%11;s=job//11;x,y,sets,people=load(j)
 X=tensor(x);Y=tensor(y);tr=np.flatnonzero(sets=='tr')
 for mode in ['exact','ste','soft']:fit(j,s,x,y,sets,people,mode,X,Y,tr)
 print(job,'ok',flush=True)
put('xnet'+str(sh),rows);put('xaux'+str(sh),aux)
