from fieldlib import *
from scipy.sparse.csgraph import maximum_flow,breadth_first_order
from scipy.sparse import csr_matrix
from twigdata import gen,seeds,fosr,gtr
idx=int(sys.argv[1]);seed=seeds[idx]
rng=np.random.default_rng(seed)
def build(A,S,k,M,h,late,active=None):
 n=len(A);J=len(S);o=J+1+M*n;z=o+1
 cap=np.zeros((z+1,z+1),np.int32)
 cap[0,1]=h if late else J
 for i in range(M):
  start=J+2+i*n
  cap[start:start+n,start:start+n]=A
  cap[start+k,z]=h
  cap[np.arange(2,J+2),start+S]=1
 cap[1,np.arange(J)+2]=1 if active is None else active
 f=maximum_flow(csr_matrix(cap),0,z)
 return f.flow_value,f.flow.toarray()
def opt(A,S,t,M,h,late):
 n,f=build(A,S,t,M,h,late)
 paths=[[]for _ in range(M)]
 J=len(S)
 for b in range(M):
  start=J+2+b*len(A)
  F=f[start:start+len(A),start:start+len(A)].copy()
  for j,s in enumerate(S):
   if f[2+j,start+s]!=1:continue
   _,pred=breadth_first_order(csr_matrix(F>0),int(s))
   node=t;route=[node]
   while node!=s:
    prev=pred[node];assert prev>=0
    F[prev,node]-=1;node=prev;route.append(node)
   paths[b].append((j,route[::-1]))
 assert sum(map(len,paths))==n
 return n,paths
A,S,T,data,*_=gen('pair4',seed);t=len(A)//2;J=len(S);X=data[4]
rows=[]
for name in ['original','tree','fosr','gtr','random','ports']:
 G=A.copy()
 if name=='tree':
  order,pr=breadth_first_order(csr_matrix(A),t,directed=False)
  G*=0
  for j in order[1:]:G[j,pr[j]]=G[pr[j],j]=1
 if name=='fosr':G=fosr(A,4,seed)
 if name=='gtr':G=gtr(A,4)
 if name=='random':
  U=np.argwhere(np.triu(1-A,1))
  for i,j in U[rng.choice(len(U),4,replace=False)]:G[i,j]=G[j,i]=1
 if name=='ports':
  for s in S[:4]:G[s,t]=G[t,s]=1
 rng2=np.random.default_rng(seed+1037)
 def routecheck(ids,graph=G):
  if not ids:return []
  group=np.array(sorted(ids),int)
  v,pp=opt(graph,S[group],t,1,16,False)
  if v!=len(ids):return None
  return [(group[j],p)for j,p in pp[0]]
 def balance(M,h,late):
  n,ps=opt(G,S,t,M,h,late)
  bins=[set(j for j,path in b)for b in ps]
  while max(map(len,bins))-min(map(len,bins))>1:
   lo=min(range(M),key=lambda x:len(bins[x]));hi=max(range(M),key=lambda x:len(bins[x]))
   for j in sorted(bins[hi]):
    if routecheck(bins[lo]|{j}) is not None:
     bins[lo].add(j);bins[hi].remove(j);break
   else:raise AssertionError
  return n,[routecheck(b)for b in bins]
 # Independent Gaussian innovations, three local measurements with variance (1,2,4).
 obs=X[:,:,None]+rng2.standard_normal((len(X),J,3))*np.sqrt([1,2,4])
 prec=np.array([1,.5,.25])
 mean=(obs@prec)/(1+sum(prec))
 gain=prec.sum()/(1+prec.sum())
 for M,h,late in itertools.product([1,2,4],[2,16],[0,1]):
  n,paths=balance(M,h,late)
  for k in [1,2,3,4,5]:
   exact=build(G,S,t,M,min(k,h),False)[0]
   if late:exact=min(h,exact)
   counts=np.zeros(M,int);sim=0.;served=0;hops=0.
   loss=(X*X).sum()
   for m,ls in enumerate(paths):
    counts[m]=len(ls)
    for j,path in ls[:k]:
     loss+=((mean[:,j]-X[:,j])**2-X[:,j]**2).sum()
     served+=1
   counts[0]+=J-n
   for m,ls in enumerate(paths):
    hops+=counts[m]/J*sum(len(path)-1 for j,path in ls[:k])
   assert served==exact==min(n,M*k)
   rows.append(dict(seed=seed,name=name,M=M,h=h,late=late,n=n,k=k,served=served,oracle=exact,gain=gain,mse=loss/X.size,pred=1-gain*served/J,hops=hops))
table('nest'+str(idx),rows)
# A counterexample for correlated innovations and a square-loss task
rho=.5
u=rng.standard_normal((32768,2));u[:,1]=rho*u[:,0]+np.sqrt(1-rho**2)*u[:,1]
def gain2(x):return 1.-np.mean((u-x)**2)
table('corr'+str(idx),[dict(seed=seed,rho=rho,coded=gain2(u.mean(1,keepdims=True)),route=gain2(u[:,:1]*np.array([1,rho])))])
