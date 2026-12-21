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
  u=u.gather(-1,ids[:,None,:].expand_as(u))
  a,b=u[:,:,::2],u[:,:,1::2]
  g=prob(r);s=g[:,:,0][:,None,:]+a*(g[:,:,1*2]-g[:,:,0])[:,None,:]+b*(g[:,:,1]-g[:,:,0])[:,None,:]+a*b*(g[:,:,3]-g[:,:,2]-g[:,:,1]+g[:,:,0])[:,None,:]
  if hard:return z.argmax(2).gather(1,(s@torch.tensor([4.,2.,1.])).long())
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
 tr,te=max([estimate(u,vv,y,v)for u,vv in zip(s,j)],key=lambda p:p[0]@weights)
 return tr,te,time.perf_counter()-t
def improve(x,y,w,v,row):
 t=time.perf_counter()
 # Start from a threshold-leaf design, keep relays and collector, optimize one local cut at a time.
 l,L=lookup(int(row['branch']),row['word'],'all')
 q=np.quantile(x,[1/3,2/3],axis=0)
 # Unused workers in canonical pair maps can be any threshold.
 assert not any(l==1)
 cut=np.where(l==0,q[0],q[1]);orient=l==0
 def enc(X):return ((X>=cut)^orient).astype(int)
 p=1<<np.arange(5,-1,-1)
 def evalword(X):return L[enc(X)@p]
 def assess():
  tr,te=estimate(evalword(x),evalword(w),y,v)
  return tr,te,time.perf_counter()-t
 tr,te,_=assess()
 assert np.allclose(te,[float(row['l'+i])for i in '123'],atol=1.e-9,rtol=0)
 F=np.column_stack([np.ones(len(y)),y])
 cache=[]
 for i in range(6):
  a=np.argsort(x[:,i],kind='stable')
  loc=np.r_[0,1+np.where(np.diff(x[a,i]))[0],len(x)]
  cache.append((a,loc))
 prev=tr.sum()
 for it in range(2):
  for i,(a,loc)in enumerate(cache):
   bits=enc(x);bits[:,i]=0;u=bits@p
   low=L[u][a];high=L[u+p[i]][a];f=F[a]
   gain=np.zeros((2,len(loc)))
   # For a prefix cell, cumsum gives the change from all-high as the first j readings switch to low.
   for k in [2,1,0]:
    for h in range(8>>k):
     s=(low>>k)==h;z=(high>>k)==h
     if not (s.any()or z.any()):continue
     delta=np.zeros((len(a)+1,f.shape[1]));delta[1:]=np.cumsum((s.astype(int)-z.astype(int))[:,None]*f,axis=0)
     for o,Q in enumerate([f[z].sum(0)+delta[loc],f[s].sum(0)-delta[loc]]):
      gain[o]+=(Q[:,1:]**2).sum(1)/np.maximum(Q[:,0],1)
   o,j=np.unravel_index(gain.argmax(),gain.shape)
   # Candidate j puts exactly the first loc[j] sorted rows below the cut.
   if gain[o,j]/len(y)>prev+1.e-11:
    orient[i]=bool(o);cut[i]=np.inf if loc[j]==len(x)else (-np.inf if loc[j]==0 else x[a[loc[j]],i])
    prev=gain[o,j]/len(y)
 tr,te,sec=assess()
 assert abs(tr.sum()-prev)<1e-8
 return tr,te,sec
if __name__=='__main__':
 j,n=map(int,sys.argv[1:3]);out=[]
 data=list(csv.DictReader(open('results/shift/lyre-fast'+str(j)+'.csv')))
 for desc,_,_,Y,V,x,w in transfer(j,n):
  for h,col in enumerate([slice(0,6),slice(6,7)]):
   y,v=Y[:,col],V[:,col]
   row=next(r for r in data if r['panel']==desc['panel'] and int(r['unit'])==desc['unit']and int(r['h'])==h and r['method']=='mean')
   seed=65400+int(desc['panel'])*599+desc['unit']*2+h
   for name,weights in [('tuned',None),('uniform',[1/3]*3),('geometric',[.5,.25,.25]),('last',[0.,0.,1.])]:
    a,b,d=improve(x,y,w,v,row)if weights is None else nested(x,y,w,v,seed,weights)
    out.append(dict(**desc,h=h,method=name,l1=b[0],l2=b[1],l3=b[2],train=a.sum()/3,sec=d))
 put('ordered'+str(j),out)
