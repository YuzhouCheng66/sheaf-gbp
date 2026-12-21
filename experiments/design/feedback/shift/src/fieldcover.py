"""Post hoc falsification: price a bit in device count, and exact random balanced coverage."""
from fieldlib import *
i=int(sys.argv[1]);P=Panel(i);N=P.all;I=str(i)
tests=list(P.tests());score=[];plans=[];cover=[]
mask=next(int(r['mask'])for r in csv.DictReader(open(res/('field-fit'+I+'.csv'))) if r['name']=='bit')
# Each side controls two sensors. Original devices 1..9,1..6,1..5.
# Hand grouping: legs vs upper+back, right vs left, limbs by upper+torso vs legs.
hand=[15,7,7][i]
M=(N+1)//2
tic=time.perf_counter()
F=P.metrics().mean(2)
for b in range(1,M):
 cases={}
 if len(P.names[b]) in {P.n//2,(P.n+1)//2}:
  for j in [b,N-b]:
   aa=[a for a,S in enumerate(P.S)if set(S).issubset(P.names[j])]
   for a in aa:cases['random',a,j]=1/len(aa)
   cases['pick',max(aa,key=lambda a:F[a,j]),j]=1.
   cases['any',F[:,j].argmax(),j]=1.
 if b in [mask,hand]:
  for j in [b,N-b]:
   aa=[a for a,S in enumerate(P.S) if set(S).isdisjoint(P.names[j])]
   if b==mask and aa:cases['exclude',max(aa,key=lambda a:F[a,j]),j]=1.
   if b==hand:cases['anatomy',F[:,j].argmax(),j]=1.
 if not cases:continue
 groups=set((a,j)for method,a,j in cases)
 for a,j in sorted(groups):
  E,O,d=P.packet(a,j)
  for src,u,X,Y in tests:
   c=P.xc[a];y=P.yc[j]
   Z,_=encode(X[:,c],E,d,6)
   mse=np.mean([np.mean((Z[:,:k]@O[:k]-Y[:,y])**2)for k in widths])*len(y)/P.unit
   for (meth,t,l),pr in cases.items():
    if (a,j)==(t,l):cover.append(dict(src=src,id=u,name=meth,b=b,group=j,a=a,w=pr,mse=mse))
print('coverage',time.perf_counter()-tic,flush=True)
# Equivalent 15J by 15J eigenproblem even when buying all devices
for n in range(2,P.n+1):
 tic=time.perf_counter()
 C=list(itertools.combinations(range(P.n),n));scores=[]
 def factor(A):
  c=np.concatenate([np.arange(j*60,(j+1)*60)for j in A])
  L=np.linalg.cholesky(P.R[np.ix_(c,c)]+ridge*np.eye(len(c)))
  D=np.linalg.solve(L,P.D[c])
  return c,L,D
 for A in C:
  _,_,D=factor(A)
  scores.append(np.linalg.eigvalsh(D.T@D)[::-1].cumsum()[[0,5]]/P.unit)
 secs=time.perf_counter()-tic
 F=np.array(scores)
 for nm in ['width','none']:
  for h,k in enumerate(widths):
   a=(F[:,h] if nm=='width' else F.mean(1)).argmax()
   plans.append(dict(name=nm,n=n,k=k,count=len(C),choices='-'.join(str(j+1)for j in C[a]),seconds=secs,gain=F[a,h]))
   c,L,D=factor(C[a])
   U=np.linalg.svd(D,full_matrices=False)[0][:,:k]
   E=np.linalg.solve(L.T,U);O=U.T@D
   d=4*np.sqrt(P.w@(P.X[:,c]@E)**2)/127
   for src,u,X,Y in tests:
    z,_=encode(X[:,c],E,d,k)
    score.append(dict(src=src,id=u,name=nm,n=n,k=k,int8=np.mean((z@O-Y)**2)))
 print('devices',n,secs,flush=True)
table('cover'+I,cover);table('price'+I,score);table('choices'+I,plans)
