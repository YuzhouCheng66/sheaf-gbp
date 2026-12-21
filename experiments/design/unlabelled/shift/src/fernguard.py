from fernstream import *
# Independent of reporting matrix. Primal is scaled by M.
class Projector:
 def __init__(self,N,B,only=False,K=4,alpha=.005):
  n=12;I=sets(n);M=len(I)
  self.only=only;self.M=M;self.K=K;grid=np.arange(1,K+1)/K
  self.a=alpha
  if only:
   init=np.ones((M,1))
   eq=sp.csc_matrix(incidence(I).T);pos=sp.eye(M,format='csc')
   C=1.;V=.0625
  else:
   q=2*K+1
   init=np.tile(np.r_[1.,grid/2,grid/2],(M,1))
   eq=sp.lil_matrix((n*(1+K)+M,M*q))
   E=np.eye(q)
   for h,e in enumerate(I):
    for i,v in enumerate(e):eq[v*(K+1):(v+1)*(K+1),h*q:(h+1)*q]=np.vstack([E[0],E[1+K*i:1+K*(i+1)]])
    eq[n*(1+K)+h,h*q:(h+1)*q]=E[K]+E[2*K]-E[0]
   # one endpoint row redundant
   take=np.ones(eq.shape[0],bool);take[n*(K+1)-1]=False
   eq=eq.tocsc()[take]
   box=np.vstack([E,E[K]-E[1:K],E[-1]-E[1+K:2*K]])
   pos=sp.kron(sp.eye(M),box,format='csc')
   C=1+np.sqrt(2*grid).sum();V=5.
  self.y=init
  self.eta=np.sqrt(2*C/(V*N*(1+(B-1)*np.sqrt(2/n/M))))
  d=init.size
  # slack (1+y,1-y,2s) in Lorentz cone
  co=sp.kron(sp.eye(d),np.array([[1.,0],[-1.,0],[0,2.]]),format='csc')
  co=co[:,np.r_[np.arange(0,2*d,2),np.arange(1,2*d,2)]]
  A=sp.vstack([sp.hstack([eq,sp.csc_matrix(eq.shape)]),sp.hstack([-pos,sp.csc_matrix(pos.shape)]),-co],format='csc')
  b=np.r_[eq@init.ravel(),-alpha*(pos@init.ravel()),np.tile([1.,1.,0.],d)]
  cones=[cb.ZeroConeT(eq.shape[0]),cb.NonnegativeConeT(pos.shape[0])]+[cb.SecondOrderConeT(3) for _ in range(d)]
  opt=cb.DefaultSettings();opt.verbose=False;opt.max_iter=120
  opt.tol_gap_abs=opt.tol_gap_rel=opt.tol_feas=2e-9
  if hasattr(opt,'max_threads'):opt.max_threads=1
  self.problem=cb.DefaultSolver(sp.csc_matrix((2*d,2*d)),np.r_[np.ones(d),-2*np.ones(d)],A,b,cones,opt)
 def rule(self):
  p=self.y[:,0]/self.M
  if self.only:return plain(p)
  return p,self.y[:,1:].reshape(self.M,2,self.K)/self.y[:,0,None,None]
 def update(self,chosen,obs):
  p,h=self.rule()
  if self.only:
   v=(obs.mean(1)-.5)**2
   grad=(np.bincount(chosen,weights=v,minlength=self.M)/p)[:,None]
  else:
   F=hat(obs,self.K);score=(h[chosen]*F).sum((1,2))
   assert score.min()>-1e-8 and score.max()<1+1.e-8
   gr=np.column_stack([1-score**2,2*score[:,None]*F.reshape(len(obs),-1)])
   grad=np.zeros_like(self.y);np.add.at(grad,chosen,gr);grad/=p[:,None]
  if self.signed:
   gr=np.column_stack([(obs**2).mean(1)-score**2,(2*(score[:,None]-obs)[:,:,None]*F).reshape(len(obs),-1)])
   if self.useguard:
    # tau = .5. g_p >= -1, g_z sqrt(h) >= -4/(3 sqrt(3)) >= -1.
    # Guard depends solely on the preceding prefix, with no information on the next edge.
    rate=self.eta/np.sqrt(p)
    l=0
    cur=np.zeros_like(grad)
    if rate.max()<=.5:
     block=self.eta*np.sqrt(self.y/self.M)/p[:,None]
     for a,g in zip(chosen,gr):
      l+=1
      cur[a]+=g*block[a]
      if cur[a].min()-rate[a]<-.5:break
    self.calls+=len(chosen)
    self.fallback+=len(chosen)-l
    gr[l:]=np.column_stack([1-score[l:]**2,2*score[l:,None]*F[l:].reshape(len(obs)-l,2*self.K)])
   grad[:]=0;np.add.at(grad,chosen,gr);grad/=p[:,None]
  self.num+=(self.y**1.5*grad**2).sum()/self.M**1.5
  self.cross=min(self.cross,(self.eta*grad*np.sqrt(self.y/self.M)).min())
  d=self.y.size
  q=1/np.sqrt(self.y)+self.eta*grad/np.sqrt(self.M)
  self.problem.update(q=np.r_[q.ravel(),-2*np.ones(d)])
  ans=self.problem.solve()
  if str(ans.status)not in ['Solved','AlmostSolved']:raise ValueError(str(ans.status))
  self.y=np.asarray(ans.x[:d]).reshape(self.y.shape);assert self.y.min()>0
  return abs(ans.obj_val-ans.obj_val_dual)
# Batched empirical rules. Logs contain queried rows only.
def stream(x,law,u,mode,N=9216,B=128,track=False):
 M=66;I=sets(12);pm=meta(12,2,law);base=np.ones(M)/M
 t=perf_counter()
 mirror=mode.startswith('Ts');fast=mode.startswith('fast')
 if mirror:
  S=Projector(N,B)
  S.signed=mode!='Ts';S.num=0;S.cross=0;S.useguard='guard'in mode;S.fallback=0;S.calls=0
  if 'meta'in mode:S.y*=((.7*pm+.3*base)*M)[:,None]
  if mode.endswith('1'):S.eta/=np.sqrt(2)
  if mode.endswith('4'):S.eta*=4
 else:
  prior=pm
  data=np.zeros((M,1 if fast else 73));count=np.zeros(M)
  p=.7*prior+.3*base
  rule=plain(p)
 initial=perf_counter()-t
 gap=0.;err=0.;ocost=0.;ucost=0.;res=[];labels=[];lo=0;maxv=0.
 while lo<N:
  hi=min(N,lo+B if mirror else max(512,2*lo))
  t=perf_counter()
  if mirror:rule=S.rule()
  p,h=rule;idx=np.searchsorted(np.r_[np.cumsum(p)[:-1],1.],u[lo:hi])
  obs=x[np.arange(lo,hi)[:,None],I[idx]]
  predicted=obs.mean(1)if fast else (hat(obs)*h[idx]).sum((1,2))
  ocost+=perf_counter()-t
  labels.append(predicted)
  err=max(err,knoter(p,h))
  if track:res.append((lo,hi,p.copy(),h.copy()))
  t=perf_counter()
  if hi<N:
   if mirror:gap=max(gap,S.update(idx,obs))
   else:
    np.add.at(data,idx,(-.25*(obs[:,:1]-obs[:,1:])**2 if fast else moments(obs)));np.add.at(count,idx,1.)
    # shrink edge-wise estimates only toward the pooled observed data
    pooled=data.sum(0)/count.sum()
    if mode=='sym':
     z=pooled;sel=np.r_[4:8,0:4]
     pooled=.5*(z+np.r_[z[0],z[1:9][sel],z[9:].reshape(8,8)[sel][:,sel].ravel()])
    H=(data+8*pooled)/(count[:,None]+8)
    floor=.05 if mode=='fast5'else max(.1,512/(hi+512))
    explore=.7*prior+.3*base
    if fast:
     rule=plain((1-floor)*assign(H[:,0])+floor*explore)
    else:
     (p1,h1),diag=solve(H)
     gap=max(gap,diag['gap'])
     w=(1-floor)*p1+floor*explore
     hnew=((1-floor)*p1[:,None,None]*h1+floor*explore[:,None,None]*plain(p1)[1])/w[:,None,None]
     rule=(w,hnew)
  ucost+=perf_counter()-t
  lo=hi
 return np.concatenate(labels),res,dict(fallback=S.fallback/max(1,S.calls) if mirror else 0,energy=S.num/N if mirror else 0,stepmin=S.cross if mirror else 0,sec=initial+ocost+ucost,setup=initial,query=ocost,update=ucost,err=err,gap=gap)

from scipy.special import expit
def run(j):
 _,_,P=fetch(j);z=P[512:-1024];name=identity(j);law=name['law']
 rows=[]
 for shift in [0,1]:
  x=z.copy()
  if shift:x[4608:]=x[4608:,np.random.default_rng(1800301+j).permutation(12)]
  H=statistics(x)
  match=evaluate(x,plain(assign(H[:,0]))).mean()
  rule,diag=solve(H,alpha=0.,floor=.00001)
  oracle=evaluate(x,rule).mean()
  info=dict(**name,shift=shift,match=match,ref=oracle,uniform=x.var(1).mean()*5/11,meta=evaluate(x,plain(meta(12,2,law))).mean(),referr=diag['err'])
  for r in range(2):
   u=np.random.default_rng(562800+10*j+r).uniform(size=len(x))
   for mode in ['Ts','Tssigned4','Tsguard1','Tsguard4','Tsguardmeta1','Tsguardmeta4','fast']:
    y,L,rec=stream(x,law,u,mode,track=True)
    b=np.concatenate([draw(x[l:h],plain(p),u[None,l:h])[0]for l,h,p,_ in L])
    w=expit(2*np.r_[0,np.cumsum((b-.5)**2-(y-.5)**2)[:-1]])
    assert np.sum((b+w*(y-b)-.5)**2)<=min(np.sum((v-.5)**2)for v in [b,y])+np.log(2)/2+1e-5
    E=[];R=[];Z=[]
    for l,h,p,H in L:
     m=x[l:h].mean(1)[:,None]
     raw=x[l:h,sets(12)].mean(2)-m
     edge=predict(x[l:h],(p,H))-m
     mix=raw+w[l:h,None]*(edge-raw)
     E.extend((edge**2)@p);R.extend((raw**2)@p);Z.extend((mix**2)@p)
    rows.append(dict(**info,draw=r,mode=mode,risk=np.mean(E),raw=np.mean(R),mix=np.mean(Z),first=np.mean(E[:4608]),last=np.mean(E[4608:]),**rec))
   print(j,shift,r,'OK',flush=True)
 return rows
if __name__=='__main__':
 i,n=map(int,sys.argv[1:])
 put('guard'+str(i),[r for j in range(i,48,n)for r in run(j)])
