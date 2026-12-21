from iriscommon import *
import networkx as nx
power=2/np.log2(1/np.log(2.))
def link(x,y,n):
 i,j=np.triu_indices(n,1)
 p=x.mean(0);z=x.T@x/len(x)
 h=y.T@x/len(x);r=(x*y).T@x/len(x)
 a,b,c=np.array([[(f>>2)&1,(f>>1)&1,(f>>3)&1]for f in range(2,16,2)]).T[:,:,None]
 c=c-a-b
 p1=np.clip(a*p[i]+b*p[j]+c*z[i,j],0.,1.)
 yi=a*h[i,i]+b*h[i,j]+c*r[i,j]
 yj=a*h[j,i]+b*h[j,j]+c*r[j,i]
 gain=np.where((p1>1e-10)&(p1<1-1e-10),(yi*yi+yj*yj)/np.maximum(p1*(1-p1),1e-20),0.)
 u=gain.argmax(0);q=np.arange(len(u))
 w=np.zeros((n,n));w[i,j]=gain[u,q]
 F=np.zeros((n,n),int);F[i,j]=2*(u+1)
 return w+w.T,F+F.T
def matching(w,p,k):
 n=len(w);g=nx.Graph();g.add_nodes_from(range(2*n-2*k))
 for i in range(n):
  for j in range(i+1,n):g.add_edge(i,j,weight=round(1.e14*float(w[i,j])**p))
  for j in range(n,2*n-2*k):g.add_edge(i,j,weight=0)
 edges=[tuple(sorted((i,j)))for i,j in nx.max_weight_matching(g,maxcardinality=True)if max(i,j)<n]
 assert len(edges)==k
 return sorted(edges,key=lambda e:(-w[e],e))
def greedy(w):
 n=len(w);edges=[];seen=set()
 for i,j in sorted(it.combinations(range(n),2),key=lambda e:-w[e]):
  if i not in seen and j not in seen:edges.append((i,j));seen.update([i,j])
 return edges
def one(x,d,seed,n):
 ids=np.random.default_rng(seed).permutation(x.shape[1])[:n]
 s=x[:int(len(x)*.7),ids];t=x[int(len(x)*.8):,ids]
 offset=s[3:].mean(0);scale=s[3:].std(0)
 y=(s[3:]-offset)/scale;v=(t[3:]-offset)/scale
 t0=time.perf_counter();thr=np.median(s[:-3],axis=0)
 a=(s[:-3]>=thr).astype(float);b=(t[:-3]>=thr).astype(float)
 w,F=link(a,y,n);cost=time.perf_counter()-t0
 m=n//2;ks=sorted(set([1,m//2,m]))if n>24 else range(1,m+1)
 informed={}
 for k in ks:
  t0=time.perf_counter();edge=matching(w,1,k);tm=time.perf_counter()-t0
  informed[k]=edge,sum(w[e]for e in edge),tm
 for name,p in [('input',0),('greedy',0),('linear',1),('square',2),('shift',power),('refit',1)]:
  t0=time.perf_counter()
  if name=='input':route=sorted([(i,i+1)for i in range(0,n,2)],key=lambda e:-w[e])
  elif name=='greedy':route=greedy(w)
  elif name!='refit':route=matching(w,p,m)
  alg=time.perf_counter()-t0
  for k in ks:
   opt,den,tm=informed[k]
   edges=opt if name=='refit'else route[:k]
   ratio=sum(w[e]for e in edges)/den
   assert ratio<=1+1e-8 and (name!='square' or ratio>=(.5**.5)-1e-7)
   t0=time.perf_counter()
   i,j=map(np.asarray,zip(*edges));f=F[i,j]
   def bits(u):return ((f>>(2*u[:,i]+u[:,j]).astype(int))&1).astype(float)
   A,B=bits(a),bits(b)
   def local(Y,mode):
    out=[]
    for ix in [i,j]:
     Y0=y[:,ix]
     Q0=((1-A)*Y0).sum(0)/np.maximum((1-A).sum(0),1.)
     Q1=(A*Y0).sum(0)/np.maximum(A.sum(0),1.)
     pred=(1-mode)*Q0+mode*Q1
     out.append((pred*(2*Y[:,ix]-pred)).sum(1).mean())
    return sum(out)
   assert abs(local(y,A)-den*ratio)<1.e-7
   gain=local(v,B);lt=time.perf_counter()-t0
   t0=time.perf_counter()
   A=np.column_stack((np.ones(len(A)),A));B=np.column_stack((np.ones(len(B)),B))
   fit=np.linalg.lstsq(A,y,rcond=1e-10)[0];est=B@fit
   joint=np.mean((est*(2*v-est)).sum(1));jt=time.perf_counter()-t0
   yield dict(panel=d,seed=seed,n=n,k=k,rule=name,ratio=ratio,train=den*ratio/n,local=gain/n,affine=joint/n,power=p,edge_sec=cost,match_sec=tm if name=='refit'else alg,local_sec=lt,affine_sec=jt,bits=n+m+k)
if __name__=='__main__':
 j,N=map(int,sys.argv[1:3]);d=['04','08'][j%2]
 x=np.load('private/jo/PEMS'+d+'.npz')['data'][:,:,0].astype(float)
 puti('route'+str(j),[r for n in [6,12,24,48,96]for r in one(x,d,991115+j,n)])
