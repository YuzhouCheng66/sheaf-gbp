from fieldlib import *
arg=int(sys.argv[1])
P=Panel(arg);I=str(arg);J=P.n;N=P.all
tests=list(P.tests())
score=[];design=[]
def add(method,src,u,k,y,yp):
 score.append(dict(name=method,src=src,id=u,k=k,int8=np.mean((y-yp)**2)))
for m in [2,3]:
 if len(P.L)<m:continue
 plans=list(itertools.combinations(P.L,m))
 T=[];tic=time.perf_counter()
 for devices in plans:
  c=np.concatenate([np.arange(j*60,(j+1)*60) for j in devices])
  y=P.yc[N];H=np.linalg.inv(np.linalg.cholesky(P.R[np.ix_(c,c)]+ridge*np.eye(len(c))))
  G=H@P.D[np.ix_(c,y)]
  U,s,_=np.linalg.svd(G,full_matrices=False);U=U[:,:6]
  E=H.T@U;O=U.T@G
  d=4*np.sqrt(P.w@(P.X[:,c]@E)**2)/127
  T.append((c,E,O,d,s*s/P.unit))
 secs=time.perf_counter()-tic
 F=np.array([r[-1].cumsum()[[0,5,-1]]for r in T])
 for typ in ['width','none','wide']:
  for h,k in enumerate(widths):
   a=np.argmax(F[:,:2].mean(1) if typ=='none' else F[:,h if typ=='width' else -1])
   c,E,O,d,_=T[a]
   design.append(dict(m=m,name=typ,k=k,pair='-'.join(str(t+1)for t in plans[a]),gain=F[a,h],seconds=secs))
   for src,u,X,Y in tests:
    z,_=encode(X[:,c],E,d,k)
    add(typ+str(m),src,u,k,Y[:,y],z@O[:k])
if P.cond=='all':
 # Full identity. Encode the most recent 3-vector directly for k=6, or its first PC for k=1.
 for k in widths:
  preds=[]
  for j in P.J:
   x=np.arange(j*60+57,j*60+60)
   Q=np.eye(3) if k==6 else np.linalg.eigh(P.R[np.ix_(x,x)])[1][:,-1:]
   d=4*np.sqrt(P.w@(P.X[:,x]@Q)**2)/127
   preds.append((x,Q,d))
  for src,u,X,Y in tests:
   y=[]
   for j,(x,Q,d) in enumerate(preds):
    z,_=encode(X[:,x],Q,d,Q.shape[1])
    z=(z@Q.T)*P.sx[x]+P.mx[x]
    y.append(np.tile(z,(1,5)))
   add('persistence',src,u,k,Y,(np.concatenate(y,1)-P.my)/P.sy)
table('ext'+I,score);table('more'+I,design)
