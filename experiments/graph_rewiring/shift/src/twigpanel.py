"""Readout maps and split-aware prediction for TWIG. All response kernels map m x batch to m x batch."""
from twigmasks import *
lamgrid=(.05,.2,1.,4.)
reggrid=(1e-10,1e-5,.001,.01,.1,1.,10.)

def oracle(A,u,S,T):
 J=np.diag(1+u*A.sum(1))-u*A
 return solve(J,np.eye(len(A))[:,S],assume_a='pos')[T]

def two_pass(a,u,S):
 n=len(a)
 # Fixed precision is eliminated before rhs messages arrive.
 root=0
 order,par=csgraph.breadth_first_order(csr_matrix(a),root,directed=False)
 assert len(order)==n and a.sum()==2*n-2
 q=1+u*a.sum(1);seq=[(int(i),int(par[i])) for i in order[1:]]
 for i,j in reversed(seq):q[j]-=u*u/q[i]
 assert q.min()>0
 b=u/q;inv=1/q
 def forward(X):
  f=np.zeros((n,len(X)));f[S]=X.T
  for i,j in reversed(seq):f[j]+=b[i]*f[i]
  f[0]*=inv[0]
  for i,j in seq:f[i]=inv[i]*f[i]+b[i]*f[j]
  return f
 return forward

def bp(a,u,S,T,D,ref):
 n=len(a);e=edges(a)
 i,j=np.r_[e,e[:,::-1]].T;k=len(e)
 rev=np.r_[np.arange(k,2*k),np.arange(k)]
 collect=csr_matrix((np.ones(len(j)),(j,np.arange(len(j)))),shape=(n,len(j)))
 diag=1+u*a.sum(1)
 fields=np.eye(n)[:,S]
 weights=[];b=np.zeros((len(i),len(S)));g=np.zeros(len(i))
 norm=np.maximum(np.linalg.norm(ref,axis=1),1.e-140)
 for r in range(1,513):
  res=diag-u*(collect@g)
  g=u/(res[i]+u*g[rev]); weights.append(g)
  b=g[:,None]*((fields+collect@b)[i]-b[rev])
  inv=1./(diag-u*(collect@g))
  W=(fields+collect@b)[T]*inv[T,None]
  err=np.max(np.linalg.norm(ref-W,axis=1)/norm)
  if r==D:sd=W.copy()
  if r>=D and err<1.e-8:break
 assert err<1.e-7,(err,n,u)
 def forward(X):
  f=np.zeros((n,len(X)));f[S]=X.T
  z=np.zeros((len(i),len(X)))
  for w in weights:z=w[:,None]*((f+collect@z)[i]-z[rev])
  return ((f+collect@z)[T]*inv[T,None]).T
 return W,sd,forward,r,err,len(i)*r+n

def chord(a,u,S,T,pairs):
 n=len(a);ii,jj=pairs.T
 U=np.sqrt(u)*(np.eye(n)[:,ii]-np.eye(n)[:,jj])
 f=two_pass(a,u,S)
 V=two_pass(a,u,np.arange(n))(U.T)
 # Separate the two endpoint messages and the k-dimensional correction.
 mat=solve(np.eye(len(ii))+U.T@V,V[T].T,assume_a='pos').T*np.sqrt(u)
 def forward(X):
  z=f(X)
  return (z[T]-mat@(z[ii]-z[jj])).T
 return forward

def localfit(H,data):
 X,Y,V,W=data[:4];mx=X.mean(0);my=Y.mean(0)
 z=(X-mx)@H.T
 den=(z*z).sum(0)
 beta=((Y-my)*z).sum(0)/np.where(den>0,den,1)
 F=H*beta[:,None];b=my-mx@F.T
 return np.mean((V@F.T+b-W)**2),F,b,beta

def mixfit(H,data):
 # P x targets x sources. Normalize using only training feature energy.
 X,Y,V,W=data[:4];mx=X.mean(0);my=Y.mean(0)
 xx=X-mx;yy=Y-my
 C=xx.T@xx/len(X);B=yy.T@xx/len(X)
 F=H.transpose(1,0,2)
 G=F@C@F.transpose(0,2,1)
 s=np.sqrt(np.maximum(np.diagonal(G,axis1=1,axis2=2),1.e-280))
 D=F/s[:,:,None]
 cov=D@C@D.transpose(0,2,1);rhs=(D*B[:,None,:]).sum(-1)
 val=None
 for lam in reggrid:
  co=np.linalg.solve(cov+lam*np.eye(len(H)),rhs[:,:,None])[:,:,0]/s
  L=(co[:,:,None]*F).sum(1);b=my-mx@L.T
  score=np.mean(((V@L.T+b)-W)**2)
  if val is None or score<val[0]:val=(score,L,b,co.T,lam)
 return val

def lin(H,data):
 X,Y,V,W=data[:4];mx=X.mean(0);my=Y.mean(0)
 z=(X-mx)@H.T
 sd=np.maximum(z.std(0),1e-140)
 z=z/sd
 C=z.T@z/len(X);B=(Y-my).T@z/len(X)
 ans=None
 for q in reggrid:
  U=np.linalg.solve(C+q*np.eye(len(C)),B.T).T/sd
  L=U@H;b=my-mx@L.T
  score=np.mean(((V@L.T+b)-W)**2)
  if ans is None or score<ans[0]:ans=(score,L,b,U,q)
 return ans
def matseries(a,S,T,D):
 P=csr_matrix(a/a.sum(1,keepdims=True));n=len(a)
 def allsteps(X,coeff=None):
  h=np.zeros((n,len(X)));h[S]=X.T
  f=np.zeros((len(T),len(X)));H=[]
  for r in range(D):
   h=P@h
   if coeff is None:H.append(h[T])
   else:f+=coeff[r,:,None]*h[T]
  return np.array(H)if coeff is None else f.T
 return allsteps
def actual(fn,X,check):
 ans=fn(X[:32])
 diff=np.max(abs(ans-check[:32]))
 assert diff<1e-5,(diff,np.max(abs(check)))
 return timing(fn,X)

def run(tag,seed):
 a,S,T,data,D,sd,nodes=gen(tag,seed);n=len(a);m=len(S)
 X,Y,V,W,Z,U=data
 graphs,tm,pairs,ordr,tc=design(a,S,T,data,seed)
 dist=csgraph.shortest_path(csr_matrix(a),unweighted=True)
 res=[];pulses=[];parts={};gaps=[]
 if tag not in ('p04','p08'):
  # True operator inferred from noiseless training rows for scoring only.
  teacher=np.linalg.lstsq(X,Y,rcond=None)[0].T;assert np.max(abs(Z@teacher.T-U))<1.e-8
 else:teacher=None
 def emit(method,name,F,b,apply,cost,fit,ms,hops,store,**kw):
  F=F.copy();K=Z@F.T+b
  us=actual(apply,Z,K)
  cache=timing(lambda x:x@F.T+b,Z,25)
  d=dict(task=tag,seed=seed,method=method,graph=name,graph_s=cost,fit_s=fit,
     msg=ms,hops=hops,us=us,cache_us=cache,bytes=int(store*8),cache_bytes=8*(m*m+m),
     **scores(tag,U,K,sd),**capacity(F),**kw)
  d['rank']=np.linalg.matrix_rank(F,tol=1.e-6)
  if teacher is not None:
   d['pop']=np.linalg.norm(F-teacher)**2/m+np.mean(b*b)
   d['align']=np.sum((teacher*F).sum(1)**2)/max(np.sum(F**2),1.e-90)
  res.append(d)
  return d
 def topmap(a,k):
  f=np.eye(m)[ordr[:,:k]].transpose(1,0,2)
  return f
 prior=Y.mean(0)
 emit('prior','none',np.zeros((m,m)),prior,lambda z:np.broadcast_to(prior,(len(z),m)),0.,0.,0,0,m)
 for k in (1,4,m):
  st=clock();H=topmap(a,k)
  v,F,b,c,q=mixfit(H,data)
  setup=clock()-st
  ix=ordr[:,:k];ph=int(dist[T[:,None],S[ix]].sum())
  # Fit in sorted order. Dense forward does not require topology.
  if k==m:
   st=clock();v,F,b,c,q=lin(np.eye(m),data);setup=clock()-st
   op=lambda z:z@F.T+b
  else:op=lambda z:np.einsum('btp,pt->bt',z[:,ix],c)+b
  emit('ridge'+str(k)if k<m else 'dense','direct',F,b,op,tc if k<m else 0.,setup,k*m,ph,m*(k+1),reg=q,valid=v)
 # Compress before the readout only in this comparison, never before computing the graph.
 for name,g in graphs.items():
  z=geom(g,S,T,dist,D)
  treeflag=z['edges']==n-1
  st=clock()
  best=None
  for u in lamgrid:
   if treeflag:
    func=two_pass(g,u,S);H=func(np.eye(m))[T]
   else:H=oracle(g,u,S,T)
   v,F,b,coeff=localfit(H,data)
   if best is None or v<best[0]:best=(v,F,b,coeff,u,H)
  v,F,b,coeff,u,H=best
  exact=oracle(g,u,S,T)
  err=np.max(np.linalg.norm(exact-H,axis=1)/np.maximum(np.linalg.norm(exact,axis=1),1e-140))
  if treeflag:
   func=two_pass(g,u,S)
   f=lambda x,func=func:func(x)[T].T
   rounds=int(z['span']);msg=2*z['edges'];hops=2*z['physical'];size=2*n
  else:
   Hbp,cut,f,rounds,err,size=bp(g,u,S,T,D,H)
   msg=2*z['edges']*rounds;hops=2*z['physical']*rounds
   H=Hbp
   v,F,b,coeff=localfit(H,data)
  assert err<1.e-7
  def live(x,f=f,c=coeff,b0=b):return f(x)*c+b0
  fit=clock()-st
  out=emit('gbp',name,F,b,live,tm[name],fit,msg,hops,size+2*m,**z,lam=u,valid=v,err=err,rounds=rounds)
  parts[name]=(out,F,b,live)
  if tag.startswith('pair') and 'cross'in z:
   assert out['pop']>=1-z['cutrank']/m-1e-5
  if not treeflag:
   v0,F0,b0,_=localfit(cut,data)
   out['budget_mse']=np.mean((Z@F0.T+b0-U)**2);out['budget_msg']=2*z['edges']*D
  if name not in ('orig','base','task1','rand','gtr','fosr','taskG','usage','shuffle'):continue
  st=clock()
  series=matseries(g,S,T,D)
  R0=series(np.eye(m))
  v,L,bb,c,q=mixfit(R0,data)
  emit('walk',name,L,bb,lambda x:series(x,c)+bb,tm[name],clock()-st,2*z['edges']*D,2*z['physical']*D,D*m+m+len(g),**z,valid=v,reg=q,rounds=D)
  # Upper control with all receiver values freely pooled. Not a local MPNN.
  st=clock();v,L,bb,c,q=lin(F,data)
  emit('pooled',name,L,bb,lambda x:live(x)@c.T+(bb-b@c.T),tm[name],fit+clock()-st,msg+m*(m-1),hops+int(dist[np.ix_(T,T)].sum()),size+3*m+m*m,**z,valid=v,reg=q,rounds=rounds)
 for fam in ('task','base'):
  group=[parts[fam+(str(i)if fam=='task'or i>1 else '')] for i in range(1,5)]
  items,H,bb,ops=zip(*group)
  add=lambda key:sum(w[key]for w in items)
  def signals(x):return np.stack([op(x)-b0 for op,b0 in zip(ops,bb)])
  for kind in ('avg4','stack4'):
   st=clock()
   if kind=='avg4':
    L=np.mean(H,0);b0=np.mean(bb,0);c=np.ones((4,m))/4
    v=np.mean((V@L.T+b0-W)**2);q=0.
   else:v,L,b0,c,q=mixfit(np.array(H),data)
   r=emit(kind,fam,L,b0,lambda x:np.einsum('pbt,pt->bt',signals(x),c)+b0,add('graph_s')-(3*tc if fam=='task' else 0.),add('fit_s')+clock()-st,add('msg'),add('hops'),add('bytes')//8+5*m,valid=v,reg=q,edges=add('edges'))
   if fam=='base' and tag.startswith('pair'):assert r['pop']>=1-4/m-1e-5


 base=graphs['base']
 extra=edges(a-base)
 extra=extra[np.random.default_rng(4007+seed).permutation(len(extra))]
 dt=csgraph.shortest_path(csr_matrix(base),unweighted=True)
 for typ,seq,sizes in [('chord',pairs,(1,m//4,m)),('restore',extra,sorted(set([min(len(extra),m),len(extra)])))]:
  for k in sizes:
   subset=seq[:k];g=base+adjacency(n,subset)
   z=geom(g,S,T,dist,D)
   start=clock();best=None
   for u in lamgrid:
    fx=chord(base,u,S,T,subset)
    H=fx(np.eye(m)).T
    v,F,b,c=localfit(H,data)
    if best is None or v<best[0]:best=(v,F,b,c,u,H,fx)
   v,F,b,c,u,H,fx=best
   fit=clock()-start
   exact=oracle(g,u,S,T)
   er=np.max(np.linalg.norm(exact-H,axis=1)/np.maximum(np.linalg.norm(exact,axis=1),1.e-140))
   # Cancellation on very long road paths is checked on the calibrated outputs too.
   v2,F2,b2,c2=localfit(exact,data)
   dif=np.max(np.abs(F2-F))
   assert dif<2.e-5,(tag,seed,typ,k,u,dif,er)
   # Tree routing on physical roads, root 0 gets 2k endpoint values and sends k differences to each sink.
   wire=int(2*(n-1)+dt[0,subset].sum()+k*dt[0,T].sum())
   r=emit(typ,str(k),F,b,lambda x:fx(x)*c+b,tm['base']+(tc if typ=='chord' else 0),fit,2*(n-1)+2*k+k*m,wire,2*n+2*m+k*m,**z,lam=u,valid=v,err=er,calerr=dif,rankadd=k)
   if tag.startswith('pair'):assert r['pop']>=1-(k+1)/m-1e-5
   if typ=='restore' and k==len(extra):assert abs(r['mse']-parts['orig'][0]['mse'])<1.e-5
 # Data unit diagnostic.
 H=np.linalg.lstsq(X-X.mean(0),Y-Y.mean(0),rcond=None)[0]
 s=np.linalg.svd((X-X.mean(0))@H/np.sqrt(len(X)),compute_uv=False)
 out=res[0];out['first']=s[0]**2/(s@s);out['cum4']=s[:4]@s[:4]/(s@s)
 out['train_energy']=s@s/m
 out['S']=' '.join(map(str,nodes[S]));out['T']=' '.join(map(str,nodes[T]))
 return res
if __name__=='__main__':
 group,i,size=sys.argv[1:]
 todos=[(t,s+r)for s in range(91700,91712)for r in (0,100000) for t in ('p04','p08')]
 rows=[]
 for t,s in todos[int(i)::int(size)]:
  st=clock();z=run(t,s)
  rows+=z
  print(t,s,len(z),round(clock()-st,3),flush=True)
 save(group+i,rows)
