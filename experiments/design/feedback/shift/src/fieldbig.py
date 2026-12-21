from fieldlib import *
import torch
from torch import nn
torch.set_num_threads(1);torch.set_num_interop_threads(1)
idx=int(sys.argv[1]);arg=idx%3;seed=idx//3
P=Panel(arg);arrays=list(P.tests())
P.S.append(tuple(P.L));P.xc.append(np.arange(P.m*60))
H=np.linalg.inv(np.linalg.cholesky(P.R+ridge*np.eye(P.R.shape[0])))
P.H.append(H);P.T.append(H@P.D)
fits=list(csv.DictReader(open(res/('field-fit%d.csv'%arg))))
def tensor(a):return torch.as_tensor(np.ascontiguousarray(a),dtype=torch.float32)
def residual(a,b):
 net=nn.Sequential(nn.Linear(a,96),nn.GELU(),nn.Linear(96,b))
 nn.init.zeros_(net[-1].weight);nn.init.zeros_(net[-1].bias)
 return net
class Packet(nn.Module):
 def __init__(self,E,D,d):
  super().__init__()
  self.E=nn.Parameter(tensor(E/(127*d)));self.D=nn.Parameter(tensor(D*(127*d[:,None])))
  self.de=residual(E.shape[0],E.shape[1])
  self.dd=residual(E.shape[1],D.shape[1])
 def code(self,x):
  z=((x@self.E+self.de(x))*127).clamp(-127,127)
  return ((z.round()-z).detach()+z)/127
 def pred(self,c,k):
  if k<c.shape[1]:c=torch.cat([c[:,:k],torch.zeros_like(c[:,k:])],1)
  return c@self.D+self.dd(c)
def run(a,b,ks):
 torch.manual_seed(seed+175)
 c=P.xc[a];y=P.yc[b];K=max(ks)
 E,D,d=P.packet(a,b);net=Packet(E[:,:K],D[:K],d[:K])
 x=tensor(P.X[:,c]);Y=tensor(P.Y[:,y]);w=tensor(P.w*len(x))
 opt=torch.optim.AdamW(net.parameters(),lr=.001)
 start=time.perf_counter()
 for epoch in range(24):
  for i in torch.randperm(len(x)).split(128):
   z=net.code(x[i])
   loss=sum((((net.pred(z,k)-Y[i])**2).mean(1)*w[i]).mean()for k in ks)/len(ks)
   opt.zero_grad(set_to_none=True);loss.backward();opt.step()
 secs=time.perf_counter()-start
 net.eval()
 with torch.no_grad():
  for k in ks:
   ts=[]
   for _ in range(4):
    start=time.perf_counter()
    for _ in range(75):
     wire=torch.round(net.code(x[:1])[:,:k]*127).to(torch.int8)
     pack=wire.numpy().tobytes()
     z=torch.zeros((1,K));z[0,:k]=torch.from_numpy(np.frombuffer(pack,np.int8).copy()).float()/127
     forecast=net.pred(z,k)[:,:15]
    ts.append((time.perf_counter()-start)*1e6/75)
   cost.append(dict(name=name,mask=b,pair=a,k=k,fit=secs/len(ks),us=np.median(ts[1:]),npars=sum(p.numel()for p in net.parameters())/len(ks),count=len(y)//15))
   for src,u,X,V in arrays:
    code=net.code(tensor(X[:,c]))
    wire=(code[:,:k]*127).round().to(torch.int8)
    assert wire.numpy().nbytes==len(X)*k
    z=torch.zeros_like(code);z[:,:k]=wire.float()/127
    pred=net.pred(z,k).numpy()
    mse=np.mean((V[:,y]-pred)**2)
    assert np.isfinite(mse)
    rows.append(dict(name=name,src=src,id=u,k=k,mask=b,count=len(y)//15,loss=mse))
rows=[];cost=[]
for name in ['width','bit','none']:
 for r in fits:
  if r['name']!=name:continue
  k=int(r['k'])
  if name=='width' or k==1:
   run(len(P.S)-1,int(r['mask']),[k] if name=='width'else widths)
 print(idx,name,flush=True)
table('big'+str(idx),rows);table('bigtime'+str(idx),cost)
