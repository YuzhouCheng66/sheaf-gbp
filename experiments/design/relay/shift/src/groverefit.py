from grovealloc import *
import torch
from torch import nn
import copy
torch.set_num_threads(1);torch.set_num_interop_threads(1)
def module(x,y,method,weight):
    if method=='linear':return nn.Linear(x,y,bias=False)
    class Residual(nn.Module):
        def __init__(self):
            super().__init__()
            self.skip=nn.Linear(x,y,bias=False)
            self.rest=nn.Sequential(nn.Linear(x,48),nn.SiLU(),nn.Linear(48,y))
            if method in ("warm","coldzero"):
                if method=='warm': self.skip.weight.data.copy_(torch.tensor(weight.T.copy(),dtype=torch.float))
                nn.init.zeros_(self.rest[-1].weight);nn.init.zeros_(self.rest[-1].bias)
        def forward(self,u):return self.skip(u)+self.rest(u)
    return Residual()
class Chain(nn.Module):
    def __init__(self,plan,method,prefix):
        super().__init__()
        w,r,c=plan
        factory=lambda a:module(*a.shape,method,a)
        self.trunk=factory(w);self.copy=prefix;self.bs=[a.shape[1]for a in r]
        self.edges=nn.ModuleList([]if self.copy else [factory(a)for a in r])
        self.readout=nn.ModuleList([factory(a)for a in c])
    def forward(self,x):
        z=self.trunk(x)
        return torch.cat([f(z[:,:self.bs[j]] if self.copy else self.edges[j](z))for j,f in enumerate(self.readout)],dim=1)
def train(p,plan,i,seed,method,policy,prefix):
    n=p.n;s=p.s;k=plan[0].shape[1]
    x=torch.tensor(p.X,dtype=torch.float)
    y=torch.tensor(np.column_stack(p.Y),dtype=torch.float)
    torch.manual_seed(332015+seed)
    net=Chain(plan,method,prefix)
    def loss(rows):return (net(x[rows])-y[rows]).square().sum(dim=1)
    start=time.perf_counter()
    opt=torch.optim.AdamW(net.parameters(),lr=0.001,weight_decay=0.0005)
    best=np.inf;rng=torch.Generator().manual_seed(707613+seed)
    for ep in range(31):
        if ep>0:
            for rows in torch.randperm(n,generator=rng).split(256):
                opt.zero_grad();loss(rows).mean().backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
                opt.step()
        with torch.no_grad():
            score=loss(slice(n,s)).mean().item()
            if ep==0 and method=='warm':assert abs(score-p.evaluate(plan)[1])<2.e-5
            if score<best:
                state=copy.deepcopy(net.state_dict());best=score;epoch=ep
    fit=time.perf_counter()-start;net.load_state_dict(state);net.eval()
    with torch.no_grad():
        err=p.units(loss(slice(s,None)).double().numpy())
        times=[]
        for rep in range(30):
            start=time.perf_counter();net(x[s:s+32]);times.append((time.perf_counter()-start)*1.e6/32)
    return dict(policy=policy,cost=k+sum(net.bs),fold=i,src=p.name,k=k,method=method,seed=seed,epoch=epoch,val=best,test=err.mean(),fit=fit,
       size=sum(t.numel()for t in net.parameters()),us=np.median(times[5:])),err
def single(ix):
    i=[0,6,7,8][ix//3];seed=ix%3+3
    rows=[];units=[]
    for p in subjects(i):
        _,w,_=build(p)
        for policy,plan,prefix,methods in (
            ('shared3',p.fixed(3),True,['warm','nonlinear','coldzero']),
            ('joint',p.opt()[1],False,['warm','nonlinear','coldzero']),
            ('pooled',p.plan(p.pool[:,:5]),False,['warm']),
            ('nested',p.nested(),True,['warm']),
            ('free',w['free_train'][1],False,['warm','nonlinear'])):
            for name in methods:
                r,u=train(p,plan,i,seed,name,policy,prefix)
                rows.append(r);print(ix,p.name,policy,name,r['test'],flush=True)
                for j,v in enumerate(u):units.append(dict(fold=i,src=p.name,policy=policy,seed=seed,method=name,unit=j,test=v))
    save('refit'+str(ix),rows);save('runits'+str(ix),units)
if __name__=='__main__':single(int(sys.argv[1]))
