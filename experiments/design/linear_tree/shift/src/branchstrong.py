from branchbase import *
import torch
from torch import nn
torch.set_num_threads(1);torch.set_num_interop_threads(1)
i=int(sys.argv[1]);job=i%4;seed=53+i//4
X,Y,x,y,_=robot(job%2)
arms=[]if job<2 else [[0,1,2],[3,4,5,6]]
P=Net(X,Y,x,y,arms)
idx=int(next(csv.DictReader(open(res/('branch-meta%d.csv'%job))))['mask'])
N=127
def tt(x):return torch.from_numpy(np.array(x,dtype=np.float32,order='C'))
def resid(a,b,h):
 m=nn.Sequential(nn.Linear(a,h),nn.SiLU(),nn.Linear(h,b))
 nn.init.zeros_(m[-1].weight);nn.init.zeros_(m[-1].bias);return m
def narrow(z):
 u=z.clamp(-1,1)
 return u+(torch.round(127*u)/127-u).detach()
class Relay(nn.Module):
 def __init__(self,maps,k,h=96):
  super().__init__()
  E,F,O=maps
  s=4*np.sqrt(np.maximum(np.diag(E.T@P.Q@E),1e-12))
  W=E@F;r=4*np.sqrt(np.maximum(np.diag(W.T@P.Q@W),1e-12))
  self.feat=nn.Parameter(tt((E/s).T.reshape(7,7,3)[np.arange(7),np.arange(7)]))
  self.w=nn.Parameter(torch.randn(7,3,12)*.12)
  self.bias=nn.Parameter(torch.zeros(7,12))
  self.v=nn.Parameter(torch.zeros(7,12))
  if arms:
   self.bridge=nn.Parameter(tt(s[:,None]*F/r))
   self.register_buffer('mask',tt(np.repeat(np.array([[1,0]]*3+[[0,1]]*4),2,axis=1)))
   self.left=resid(3,2,16);self.right=resid(4,2,16)
  self.root=nn.Parameter(tt((r if arms else s)[:,None]*O))
  self.nonlin=nn.Sequential(nn.Linear(O.shape[0],h),nn.SiLU(),nn.Linear(h,h),nn.SiLU(),nn.Linear(h,k))
  nn.init.zeros_(self.nonlin[-1].weight);nn.init.zeros_(self.nonlin[-1].bias)
 def forward(self,a,wire=False):
  h=(a*self.feat).sum(-1)
  z=h+(torch.nn.functional.silu(torch.einsum('bmd,mdk->bmk',a,self.w)+self.bias)*self.v).sum(-1)
  def codec(z):
   if not wire:return narrow(z)
   q=(127*z.clamp(-1,1)).round().to(torch.int8)
   buf=q.numpy().tobytes()
   assert len(buf)==q.numel()
   return torch.from_numpy(np.frombuffer(buf,dtype=np.int8).reshape(q.shape).copy()).float()/127
  z=codec(z)
  if arms:
   z=codec(z@(self.bridge*self.mask)+torch.cat([self.left(z[:,:3]),self.right(z[:,3:])],1))
  return z@self.root+self.nonlin(z)
def encode(a):
 u=np.clip(a/6+.5,0,1);v=np.rint(u*np.array([7,7,3])).astype(np.uint8)
 q=v[:,:,0]|(v[:,:,1]<<3)|(v[:,:,2]<<6)
 assert q.nbytes==len(a)*7
 w=np.stack([q&7,(q>>3)&7,q>>6],2)
 assert np.array_equal(v,w)
 return 6*(w/np.array([7,7,3])-.5)
summ=[];scores=[]
def train(name,z):
 torch.manual_seed(seed)
 cols=task(z,7)
 if name in ['central','pack']:
  a,b=(X,x) if name=='central' else (encode(X),encode(x))
  A=tt(a.reshape(len(a),-1));B=tt(b.reshape(len(b),-1))
  model=nn.Sequential(nn.Linear(21,128),nn.SiLU(),nn.Linear(128,128),nn.SiLU(),nn.Linear(128,len(cols)))
  payload=7 if name=='pack'else 84
 else:
  A,B=tt(X),tt(x)
  maps=fitted(P,cols,18)[1]
  model=Relay(maps,len(cols),h=140 if name in ['wide','budget'] else 96)
  payload=7+4*bool(arms)
  with torch.no_grad():
   diff=np.mean((P.apply(maps)[0]-model(B,True).numpy())**2)
   assert diff<1e-4,diff
   if name.startswith('random'):
    for p in [model.feat,model.root]+([model.bridge]if arms else []):p.uniform_(-.18,.18)
 T=tt(Y[:,cols])
 opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.0001)
 epochs=72 if name in ['budget','long']else 36
 sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs,eta_min=.0002)
 tic=time.perf_counter()
 for epoch in range(epochs):
  for ids in torch.randperm(len(A)).split(512):
   pred=model(A[ids]);val=(pred-T[ids]).square().mean()
   opt.zero_grad(set_to_none=True);val.backward();opt.step()
  sched.step()
 fit=time.perf_counter()-tic
 model.eval()
 with torch.no_grad():
  forward=lambda a:model(a,True) if isinstance(model,Relay)else model(a)
  yh=forward(B).numpy()
  diff=(yh-y[:,cols])**2
  assert np.isfinite(diff).all()
  ts=[]
  for _ in range(5):
   tic=time.perf_counter()
   for b in range(100):_x=forward(B[:1])
   ts.append((time.perf_counter()-tic)*1e4)
 for j,col in enumerate(cols):scores.append(dict(name=name,mask=z,j=col,mse=diff[:,j].mean()))
 summ.append(dict(name=name,mask=z,count=len(cols),params=sum(p.numel()for p in model.parameters()),fit=fit,us=np.median(ts[1:]),bytes=payload,mse=diff.mean()))
 print(job,seed,name,z,round(diff.mean(),5),round(fit,2),flush=True)
for name,arr in [('wide',[N]),('budget',[N]),('long',[N]),('random-shared',[N]),('random-task',[idx,N-idx])]:
 for z in arr:train(name,z)
put('strong'+str(i),summ);put('strongdet'+str(i),scores)
