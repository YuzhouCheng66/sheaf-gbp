from lyrespeed import *
import torch
import torch.nn.functional as F
import itertools
torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
def network(x,y,w,v,seed,ref):
 D=torch.tensor(ref)[None,:]
 def objective(gs):return -torch.logsumexp(-60*gs/D,dim=1)/60
 t0=time.perf_counter()
 T=np.zeros((729,1+y.shape[1]));np.add.at(T,x@(3**np.arange(5,-1,-1)),np.column_stack([np.ones(len(y)),y]))
 T=(T/len(y)).reshape((3,)*6+(-1,))
 Z=torch.tensor(np.stack([T.transpose(*(sum(p,())+(6,))).reshape(9,9,9,-1)for p in P]))
 H=Z.repeat_interleave(4,dim=0)
 def kernel(p):
  a,b,c=p
  d=(a[:,0::2,:,:,None,None]*a[:,1::2,None,None,:,:]).permute(0,1,2,4,3,5).reshape(60,3,9,4)
  r=d@b
  t=torch.einsum('nijkd,nia->najkd',H,r[:,0])
  t=torch.einsum('najkd,njb->nabkd',t,r[:,1])
  t=torch.einsum('nabkd,nkc->nabcd',t,r[:,2])
  words=c.transpose(1,2)@t.flatten(1,3)
  gs=[]
  for k in (2,4,8):
   cells=words.reshape(60,k,-1,Z.shape[-1]).sum(2)
   gs.append((cells[:,:,1:].square().sum(2)/cells[:,:,0].clamp_min(1.e-18)).sum(1))
  return torch.stack(gs,1)
 torch.manual_seed(seed)
 init=[torch.randn(60,6,3,2),torch.randn(60,3,4,2),torch.randn(60,8,8)]
 for idx in (0,1):
  u=torch.arange(60)[idx::4]
  init[0][u]+=(torch.tensor([[1.,0],[0.,1],[0.,1]])if idx==0 else torch.tensor([[1.,0],[1.,0],[0.,1]]))*2
  init[1][u]+=F.one_hot(torch.tensor([0,0,0,1]if idx==0 else [0,1,1,1]),2)*2
  init[2][u]+=torch.eye(8)*3
 pars=[v.requires_grad_()for v in init]
 opt=torch.optim.Adam(pars,lr=.12)
 for epoch in range(100):
  opt.zero_grad(set_to_none=True)
  loss=-objective(kernel([v.softmax(-1)for v in pars])).sum()
  loss.backward();opt.step()
 p=[v.detach().softmax(-1)for v in pars]
 orig=kernel(p)
 def hard(q):return F.one_hot(q.argmax(-1),q.shape[-1]).double()
 def report(q):
  gains=kernel(q);idx=int((gains/D).min(1).values.argmax())
  def apply(X):
   data=X[:,sum(P[idx//4],())]
   a,b,c=[r[idx].argmax(-1).numpy()for r in q]
   u=a[np.arange(6),data]
   h=b[np.arange(3),2*u[:,::2]+u[:,1::2]]
   return c[h@np.array([4,2,1])]
  train,test=estimate(apply(x),apply(w),y,v)
  assert np.max(abs(gains[idx].numpy()-train))<1.e-9
  return train,test,time.perf_counter()-t0,idx,float((orig/D).min(1).values.max())
 out={'argmax':report([hard(a)for a in p])}
 for sweep in range(3):
  for k,m in enumerate([6,3,1]):
   for h in range(m):
    p[k].requires_grad_()
    pre=objective(kernel(p))
    grad=torch.autograd.grad(pre.sum(),p[k])[0]
    old=p[k].detach().clone();p[k]=old.clone()
    if k==2:p[k]=hard(grad)
    else:p[k][:,h]=hard(grad[:,h])
    post=objective(kernel(p))
    if sweep>0:
     bad=post<pre.detach();p[k][bad]=old[bad]
  if sweep in (0,2):out['round'if not sweep else 'polish']=report(p)
 return out

if __name__=='__main__':
 j,n=map(int,sys.argv[1:3]);out=[]
 for tag,pan in [('exact',panels(j,n)),('speed',transfer(j,n))]:
  src=list(csv.DictReader(open('results/shift/lyre-'+tag+str(j)+'.csv')))
  for desc,x,w,Y,V,_,_ in pan:
   for h,col in enumerate((slice(0,6),slice(6,7))):
    r=next(r for r in src if r['panel']==desc['panel'] and int(r['unit'])==desc['unit']and int(r['h'])==h and r['kind']=='all' and r['method']=='guard')
    d=[float(r['d'+i])for i in '123']
    for key,(tr,te,sec,idx,soft)in network(x,Y[:,col],w,V[:,col],63000+int(desc['panel'])*500+2*desc['unit']+h,d).items():
     assert min(tr/d)<=float(r['train'])+1e-8
     pri=[float(r['p'+i])for i in '123']
     out.append(dict(panel=desc["panel"],unit=desc["unit"],h=h,method=key,a1=tr[0],a2=tr[1],a3=tr[2],l1=te[0],l2=te[1],l3=te[2],sec=sec,start=idx,soft=soft,train=min(tr/d),audit=min((float(r['base'])-te)/pri)))
 put('worst'+str(j),out)
