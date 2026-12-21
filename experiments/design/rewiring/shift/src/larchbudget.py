from larchcap import *
def run(j):
 info,X,d=extra(j);I=sets(12);N=len(X);H=min(1024,N//4);M=N-H
 R,ref=reference(X,d);out=[]
 for order in ['shuffle','iid']:
  for tape in range(32):
   rng=np.random.default_rng(8200000+j*1000+tape)
   ix=rng.permutation(N)if order=='shuffle'else rng.integers(0,N,N)
   x=np.ascontiguousarray(X[ix]);u=rng.uniform(size=(N,3))
   q,_=propose(x[:H],d,u[:H,0],I);b,w=tangent(d,q)
   path=np.empty((M,5));c=min(.5,np.sqrt((1/w-1)/M))
   assert call()(x[H:],M,12,I.astype(np.int32),len(d),q,b,u[H:],w,0,c,0.,path)>=0
   gap=(R[ix[H:]]@(d-q))if order=='shuffle'else np.full(M,R.mean(0)@(d-q))
   val=dict(task=info['task'],draw=tape,stream=order,N=N,H=H,base=ref['base'],pure=gap.sum()/N,alg=(path[:,0]-w)@gap/(N*(1-w)))
   # Generate a potential alternating tape. A stopping rule uses only the observed prefix.
   h=M//2;uu=u[H:H+2*h,0];y=x[H:H+2*h]
   _,a,_=draw2(q,uu[::2],y[::2],I);_,b0,_=draw2(d,uu[1::2],y[1::2],I)
   s=np.cumsum(a-b0)
   for B in [1,4,16]:
    hits=np.flatnonzero((s<=-B)|(s>=M/B))
    stop=hits[0]+1 if len(hits)else h
    yes=bool(len(hits) and s[stop-1]>=M/B)
    gain=(gap[:stop*2:2].sum()+yes*gap[stop*2:].sum())/N
    out.append(dict(**val,B=B,stop=stop,adopt=yes,gain=gain))
 print(j,'ok',flush=True);return out
if __name__=='__main__':
 i,n=map(int,sys.argv[1:]);save('budget'+str(i),[r for j in range(i,27,n)for r in run(j)])
