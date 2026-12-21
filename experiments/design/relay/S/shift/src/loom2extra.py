from loom2image import *
import torch
from torch import nn
from torch.nn.functional import normalize
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
class Project(nn.Module):
 def __init__(self,l,v,k,h):
  super().__init__()
  A=unit(h,64)
  E=(l/(v+l*h))[:,None]*A.T
  self.enc=nn.Linear(64,k,bias=False)
  with torch.no_grad():self.enc.weight.copy_(torch.tensor(E[:k],dtype=torch.float))
  w=hidden
  self.net=nn.Sequential(nn.Linear(k,w),nn.SiLU(),nn.Linear(w,w),nn.SiLU(),nn.Linear(w,64))
  nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
 def forward(self,p):
  z=self.enc(p)
  return nn.functional.pad(z,(0,64-z.shape[1]))+self.net(z)
def run(tag,seed):
 tr=read(tag,'train');te=read(tag,'t10k')
 mu=tr.mean(0);tr-=mu;te-=mu
 lam,P=np.linalg.eigh(tr.T@tr/len(tr));U=P[:,-64:][:,::-1]
 l=lam[::-1][:64];v=l[0];D=len(mu)
 A=tr@U/np.sqrt(v);X=te@U/np.sqrt(v)
 tail=np.sum(te*te,1)-v*np.sum(X*X,1)
 A=torch.tensor(A,dtype=torch.float);X=torch.tensor(X,dtype=torch.float)
 global hidden
 rows=[]
 for name in ['early','static','extra','extra2','fixedstart']:
  hidden={'extra':135,'extra2':160}.get(name,128)
  torch.manual_seed(254895+seed)
  ks=[1,32]
  hs=[energy(l,v,64,(np.arange(64)<k).astype(float))for k in ks]if name=='early'else [
   np.ones(64)if name=='pca'else energy(l,v,64,np.r_[1.,np.full(31,.5),np.zeros(32)])]
  if name=='fixedstart':hs=hs*2
  Z=nn.ParameterList([nn.Parameter(torch.tensor(unit(h,64),dtype=torch.float))for h in hs])
  heads=nn.ModuleList([Project(l,v,k,hs[i%len(hs)])for i,k in enumerate(ks)])
  def process(i,x,noise):
   raw=x@normalize(Z[i%len(hs)],dim=1).T+noise
   return heads[i](raw)
  for stage in ['analytic','nonlinear','joint']:
   start=clock()
   if stage!='analytic':
    torch.manual_seed(258321+seed)
    for w in Z:w.requires_grad_(stage=='joint')
    for h in heads:h.enc.weight.requires_grad_(stage=='joint')
    opt=torch.optim.AdamW([{'params':Z.parameters(),'lr':.00015},{'params':heads.parameters(),'lr':.0005 if stage=='joint'else .002}],weight_decay=1.e-5)
    for epoch in range(12):
     for ids in torch.randperm(len(A)).split(512):
      x=A[ids];noise=torch.randn_like(x)
      loss=sum((process(i,x,noise)-x).square().mean()for i in range(2))
      opt.zero_grad();loss.backward();opt.step()
   elapsed=clock()-start
   # Same independent evaluation draws at each operating point.
   torch.manual_seed(79170+seed)
   with torch.no_grad():
    loss=[]
    for rep in range(24):
     eps=torch.randn_like(X)
     loss.append([(v*(process(i,X,eps)-X).square().sum(1).double().numpy()+tail).mean()/D for i in range(2)])
    risk=np.mean(loss,0);times=[]
    for i,k in enumerate(ks):
     head=heads[i];w=normalize(Z[i%len(hs)],dim=1);a=X[:64]
     tm=[]
     for _ in range(25):
      start=clock();z=head(a@w.T);tm.append((clock()-start)*1.e6/64)
     times.append(np.median(tm))
   rows.append(dict(kind=tag,seed=seed,policy=name,stage=stage,mse=risk.mean(),one=risk[0],wide=risk[1],fit_seconds=elapsed,us_core=np.mean(times),parameters=sum(p.numel()for p in list(Z)+list(heads.parameters()))))
   print(tag,name,stage,elapsed,flush=True)
 return rows
if __name__=='__main__':
 ix=int(sys.argv[1]);save('extra'+str(ix),run(['mnist','fashion'][ix//4],ix%4))
