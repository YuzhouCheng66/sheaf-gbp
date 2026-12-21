"""Validation stopping in ordinary synchronous scalar Gaussian BP."""
from twigpanel import *
from twigspeed import timed,loopy
def seq(a,S,T,u,steps):
 n=len(a);e=edges(a)
 i,j=np.r_[e,e[:,::-1]].T;k=len(e)
 rev=np.r_[np.arange(k,2*k),np.arange(k)]
 C=csr_matrix((np.ones(len(j)),(j,np.arange(len(j)))),shape=(n,len(j)))
 d=1+u*a.sum(1);x=np.eye(n)[:,S]
 b=np.zeros((len(i),len(S)));g=np.zeros(len(i))
 for r in range(1,steps+1):
  q=d-u*(C@g);g=u/(q[i]+u*g[rev])
  b=g[:,None]*((x+C@b)[i]-b[rev])
  inv=1./(d-u*(C@g))
  yield r,((x+C@b)[T]*inv[T,None])
def run(tag,seed):
 a,S,T,data,D,sd,nodes=gen(tag,seed);n=len(a);m=len(S);Z,U=data[-2:]
 graphs,tm,_,order,tc=design(a,S,T,data,seed)
 dist=csgraph.shortest_path(csr_matrix(a),unweighted=True)
 rows=[]
 for name in ('orig','fosr','gtr','taskG','task1'):
  g=graphs[name];z=geom(g,S,T,dist,D)
  for meth in ('one','early'):
   st=clock();best=None
   for u in ((.2,) if meth=='one' else lamgrid):
    for r,H in seq(g,S,T,u,1 if meth=='one' else D):
     v,F,b,c=localfit(H,data)
     if best is None or v<best[0]-1.e-12 or (abs(v-best[0])<=1.e-12 and r<best[1]):
      best=v,r,u,F,b,c
   v,r,u,F,b,c=best
   plan=loopy(g,u,S,T,r,c);fit=clock()-st;K=Z@F.T+b
   if name in ('task1','taskG') and meth=='one' and z['mind']==1 and np.all(g[np.ix_(T,S)].sum(1)==1):
    _,f,b0,_=localfit(np.eye(m)[order[:,0]],data)
    assert np.allclose(F,f,atol=1e-9) and np.allclose(b,b0,atol=1e-9)
   speed={}
   if seed in seeds[:3] and tag in ('pair4','mix4','avg4','p04','p08'):
    speed=timed(n,S,Z,b,[plan],K)
   rows.append(dict(task=tag,seed=seed,method=meth,graph=name,graph_s=tm[name],fit_s=fit,msg=2*z['edges']*r,hops=2*z['physical']*r,rounds=r,valid=v,lam=u,bytes=8*(2*z['edges']*r+2*m),**z,**scores(tag,U,K,sd),**speed))
 return rows
if __name__=='__main__':
 todo=[(t,s)for t in cases()for s in seeds]+[(t,s+r)for s in range(91700,91712)for r in (0,100000) for t in ('p04','p08')]
 out=[]
 for t,s in todo:
  out+=run(t,s)
  if len(out)%100==0:print(t,s,len(out),flush=True)
 save('stop',out)
