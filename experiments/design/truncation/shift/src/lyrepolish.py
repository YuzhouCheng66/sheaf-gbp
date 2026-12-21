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
 fit=[estimate(u,vv,y,v)for u,vv in zip(s,j)]
 idx=max(range(N),key=lambda i:fit[i][0]@weights)
 with torch.no_grad():
  def local(h):return ((h*c[idx]).sum(2)>0).numpy()
  return fit[idx],s[idx],j[idx],local(H),local(J),time.perf_counter()-t

# A relabeling of the final word determines one balanced first split and two balanced child splits.
def reorder(s,w,y,v):
 F=np.zeros((8,1+y.shape[1]));np.add.at(F,s,np.column_stack((np.ones(len(y)),y)))
 def cost(src):
  a=F[list(src)].sum(0);return a[1:]@a[1:]/max(1,a[0])
 def split(q):
  best=-1.
  for j in q[1:]:
   a=[q[0],j];b=sorted(set(q)-set(a));val=cost(a)+cost(b)
   if val>best:best=val;order=a+b
  return best+cost(q),order
 best=-1
 for pack in it.combinations(range(1,8),3):
  f=(0,)+pack;g=sorted(set(range(8))-set(f))
  a,u=split(f);b,r=split(g)
  if a+b>best:best=a+b;idx=np.argsort(u+r)
 return estimate(idx[s],idx[w],y,v)
def optimize(lib,x,y,w,v,initial,other):
 t0=time.perf_counter()
 F=np.column_stack((np.ones(len(y)),y))
 def energy(m):return (m[:,1:]**2).sum(1)/np.maximum(m[:,0],1)
 def choose(val,j):return val[j] if j<len(val)else np.inf
 p=1<<np.arange(5,-1,-1)
 cuts=[];cache=[]
 for i in range(6):
  val,id=np.unique(x[:,i],return_inverse=True)
  id=id.reshape(-1)
  H=np.array([np.bincount(id,weights=g,minlength=len(val))for g in F.T]).T
  h=H.cumsum(0)
  j=(energy(h)+energy(h[-1]-h)).argmax()
  cuts.append(choose(val,j+1));cache.append((val,id))
 cuts=np.array(cuts);fixed=np.ones(6,bool)
 def current(X,Q):return np.where(fixed[None,:],Q,X<cuts)
 # Binary symbol one denotes the lower cell, consistent with relaybook('low').
 B,_=relaybook('low')
 def tree():
  b=(~current(x,initial)).astype(int)
  Y=np.zeros((len(y),7));Y[:,:y.shape[1]]=y
  Y[:,6]=Y[:,0]
  D,I,S,_=run(lib,sufficient(b,Y),B,[0,1])
  idx=I[0,1]
  l,L=lookup(idx[0],idx[1:],'low')
  assert (l==0).all()
  return L,S[0,1].sum()
 def assess(L,score):
  z=L[current(x,initial)@p];u=L[current(w,other)@p]
  a,b=estimate(z,u,y,v)
  assert abs(a.sum()-score)<1e-8
  return a,b,time.perf_counter()-t0
 def sweep(L,score):
  G=score*len(x)
  for i,(val,id) in enumerate(cache):
   bits=current(x,initial);bits[:,i]=False;u=bits@p
   z=L[u];s=L[u+p[i]]
   # Worker cut j sends one on input values with ranks 0,...,j-1.
   # Sufficient statistics at each prefix update by differences of per-value sums.
   H=np.zeros((len(val)+1,8,F.shape[1]))
   np.add.at(H,(id+1,s),F);np.add.at(H,(id+1,z),-F)
   np.add.at(H[0],z,F)
   q=H.cumsum(0);gain=0
   for k in [8,4,2]:
    gain=gain+energy(q.reshape(-1,F.shape[1])).reshape(-1,k).sum(1)
    q=q.reshape(len(val)+1,k//2,2,-1).sum(2)
   loc=np.searchsorted(val,cuts[i])
   if not fixed[i]:assert abs(gain[loc]-G)<1.e-7
   j=gain.argmax()
   if gain[j]>G+1.e-9:fixed[i]=False;cuts[i]=choose(val,j);G=gain[j]
  return G/len(x)
 L,score=tree()
 out=[assess(L,score)]
 for step in range(3):
  prev=sweep(L,score)
  L,score=tree()
  assert score+1.e-9>=prev
  out.append(assess(L,score))
 return out
if __name__=='__main__':
 j,n=map(int,sys.argv[1:3]);lib=bind(sys.argv[3]);tag=sys.argv[4];out=[]
 og=list(csv.DictReader(open('results/shift/lyre-ordered'+str(j)+'.csv')))
 gen=panels(j,n)if tag=='dev'else transfer(j,n)
 for desc,_,_,Y,V,x,w in gen:
  for h,col in enumerate([slice(0,6),slice(6,7)]):
   y,v=Y[:,col],V[:,col];seed=65400+int(desc['panel'])*599+desc['unit']*2+h
   for name,weights in [('uniform',[1/3]*3),('geometric',[.5,.25,.25]),('last',[0.,0.,1.])]:
    (a,b),s,z,train,test,sec=nested(x,y,w,v,seed,weights)
    def save(step,g,l,elapsed):
     out.append(dict(panel=desc['panel'],unit=desc['unit'],h=h,method=name,step=step,train=g.mean(),l1=l[0],l2=l[1],l3=l[2],sec=elapsed))
    save('native',a,b,sec)
    gg,ll=reorder(s,z,y,v)
    assert gg.sum()+1e-9>=a.sum() and abs(ll[2]-b[2])<1e-10
    save('order',gg,ll,0.)
    prev=gg.mean()
    for i,(u,r,t)in enumerate(optimize(lib,x,y,w,v,train,test)):
     assert u.mean()+1.e-8>=prev
     save(i,u,r,sec+t);prev=u.mean()
  print(desc['panel'],desc['unit'],flush=True)
 put(tag+str(j),out)
