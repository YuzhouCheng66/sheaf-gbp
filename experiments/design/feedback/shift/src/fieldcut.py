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
 for M,h,late in itertools.product([1,2,4],[2,16],[0,1]):
  start=time.perf_counter()
  n,paths=opt(G,S,t,M,h,late)
  secs=time.perf_counter()-start
  pred=np.zeros_like(X);served=set();cost=[];depth=[]
  for pp in paths:
   use=set();routecost=0;length=0
   for j,path in pp:
    assert j not in served;served.add(j)
    mu=X[:,j];var=0
    for a,b in zip(path,path[1:]):
     pair=tuple(sorted((int(a),int(b))))
     assert G[a,b] and pair not in use;use.add(pair)
     # Gaussian N(child; parent,1), forward mean unchanged, variance plus 1
     var+=1;routecost+=1
    assert var==len(path)-1
    pred[:,j]=mu;length=max(length,var)
   cost.append(routecost);depth.append(length)
  assert len(served)==n
  # Unserved requests assigned to branch zero
  counts=np.array(list(map(len,paths)));counts[0]+=J-n
  rows.append(dict(seed=seed,name=name,M=M,h=h,late=late,n=n,capacity=int(G.sum()/2),theory=1-n/J,test=np.mean((X-pred)**2),hop=counts@cost/J,depth=max(depth),setup_ms=1000*secs))
table('graph'+str(idx),rows)
# Independent small DAG checks. Sources to relays with optional missing links. Sink 9.
checks=[]
for z in range(8):
 a=np.zeros((10,10),int);a[:6,6:9]=rng.random((6,3))<rng.uniform(.18,.8)
 a[6:9,9]=1
 p=rng.uniform(.1,2,6);p/=p.sum()
 valid={0};values=[]
 for mask in range(64):
  ids=[j for j in range(6)if mask>>j&1];values.append(p[ids].sum())
  if any(all(a[j,6+u] for j,u in zip(ids,perm))for perm in itertools.permutations(range(3),len(ids))):valid.add(mask)
 # An explicit independent verification of the cut value for M=2 and unrestricted h
 cut=6
 for b in range(1<<9):
  s=[j for j in range(9)if (b>>j)&1];opp=[j for j in range(10)if not(b>>j&1)]
  cut=min(cut,sum(j<6 for j in opp)+2*a[np.ix_(s,opp)].sum())
 for h,late in itertools.product([1,2,3,4,5,6],[0,1]):
  cand=[m for m in valid if m.bit_count()<=h]
  pairs=[x|y for x in cand for y in cand if not late or (x|y).bit_count()<=h]
  brute=max(values[m]for m in pairs)
  u=0
  for j in np.argsort(-p):
   x=u|(1<<int(j));active=[x>>b&1 for b in range(6)]
   if build(a,np.arange(6),9,2,h,late,active)[0]==x.bit_count():u=x
  near=values[u];assert abs(near-brute)<1e-10
  flow=build(a,np.arange(6),9,2,h,late)[0]
  assert flow==max(m.bit_count()for m in pairs)
  if h==6:assert flow==cut
  best=0
  for _ in range(32):
   C=[];s=rng.choice(6,h,replace=False)
   for b in range(2):
    if not late:s=rng.choice(6,h,replace=False)
    B=np.zeros((3,6));B[:,s]=rng.normal(size=(3,h))*a[s,6:9].T
    C.append(np.diag(np.linalg.pinv(B)@B))
   best=max(best,p@np.max(C,0))
  assert best<brute+1e-8
  checks.append(dict(seed=seed,trial=z,h=h,late=late,brute=brute,greedy=near,random=best,n=flow,cut=cut))
table('cut'+str(idx),checks)
