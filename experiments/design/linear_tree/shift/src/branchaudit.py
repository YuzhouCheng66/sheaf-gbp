"""Audit on fixed test data. No scored model is selected or changed here."""
from branchbase import *
i=int(sys.argv[1]);split=i%2
X,Y,x,y,meta=robot(split)
if i>=2:X=X[:,1::2];Y=Y[:,::2];x=x[:,1::2];y=y[:,::2]
# Recompute data overlap independently, including signed-zero distinctions
a=loadmat(root/'sarcos_inv.mat')['sarcos_inv']
b=loadmat(root/'sarcos_inv_test.mat')['sarcos_inv_test']
def overlap(a,b):
 aa=a[:,:21].copy();bb=b[:,:21].copy()
 d=set(row.tobytes()for row in aa);byte=sum(v.tobytes()in d for v in bb)
 aa[aa==0.]=0.;bb[bb==0.]=0.
 d=set(row.tobytes()for row in aa);ok=sum(v.tobytes()in d for v in bb)
 return byte,ok
bs,nu=overlap(a,b);print('overlap',bs,nu)
def floor(P):
 R=P.R;C=P.C
 p=P.p;N=P.p*[1]
 cols=list(range(p))
 def tail(B):
  s=np.linalg.svd(B,compute_uv=False)
  return s[1:]@s[1:]
 base=np.sum(np.mean(P.Y**2,axis=0))
 raw=base+loss(P.B,R,C)
 exact=fitted(P,cols,it=160)
 B=np.linalg.multi_dot(exact[1])
 single=max(tail(np.linalg.cholesky(np.linalg.inv(P.inv[np.ix_(g,g)])).T@P.B[g])for g in P.groups)
 def tangent(D):
  K=R-D;T=C-K@B
  v=base-np.sum(B*(K@B))
  for g in P.groups:
   W=np.linalg.solve(np.linalg.cholesky(D[np.ix_(g,g)]),T[g])
   v-=np.linalg.svd(W,compute_uv=False)[0]**2
  return v
 L=P.D; inv=np.linalg.inv(L)
 D0=L@L.T*(P.eigs[0]*(1-1e-10))
 vl=tangent(D0)
 D=D0.copy();best=max(vl,raw+single)
 # Any block coordinate PSD tightening remains a valid minorant.
 for seq in [np.arange(P.m),np.arange(P.m)[::-1]]:
  D=D0*.5
  for j in seq:
   g=P.groups[j];h=np.setdiff1d(np.arange(len(R)),g)
   K=R-D
   z=K[np.ix_(g,h)]
   delta=K[np.ix_(g,g)]-z@np.linalg.solve(K[np.ix_(h,h)],z.T)
   if np.linalg.eigvalsh(delta).min()>1e-10:
    D[np.ix_(g,g)]+=.96*delta
    if np.linalg.eigvalsh(R-D).min()>=0:best=max(best,tangent(D))
 assert best-1e-7<=base+exact[0]
 return dict(base=base/p,central=raw/p,cut=(raw+single)/p,tangent=vl/p,lower=best/p,feasible=(base+exact[0])/p,min_eig=np.linalg.eigvalsh(R).min())
small=Net(x-x.mean(0),y-y.mean(0),x,y,[],lam=0.)
fit=Net(X,Y,x,y,[]);audit=[]
for label,case in [('train',fit),('hindsight',small)]:
 out=floor(case)
 out.update(phase=label,bytesmatch=bs,numericmatch=nu)
 audit.append(out)
# Refine the late arm control, conditional on early shared maps.
out=[]
for job in [split+2+4*(i>=2)]:
 arms=[[0,1],[2]]if i>=2 else [[0,1,2],[3,4,5,6]]
 P=Net(X,Y,x,y,arms);N=2**P.p-1
 E,F,O=fitted(P,list(range(P.p)),18)[1]
 R=E.T@P.R@E; C=E.T@P.C; Y0=F@O
 def opt(col,start):
  B=start.copy()
  for t in range(80):
   prev=loss(B,R,C[:,col])
   for h in arms:
    r=R[np.ix_(h,h)]
    B[h]=rr(r,C[h][:,col]-R[h]@B+r@B[h],2)
   val=loss(B,R,C[:,col])
   if prev-val<1e-10:break
  return val,B
 fittedmaps={}
 for z in range(1,N+1):
  col=task(z,P.p)
  b=np.linalg.solve(R,C[:,col])
  for h in arms:
   b[h]=rr(np.eye(len(h)),b[h],2)
  v,B=min([opt(col,Y0[:,col]),opt(col,b)],key=lambda t:t[0])
  G=carrier(B,arms,2)
  D=np.linalg.solve(G.T@R@G,G.T@C[:,col])
  assert loss(G@D,R,C[:,col])<=v+1e-7
  fittedmaps[z]=(v,(E,G,D))
 m=int(next(csv.DictReader(open(res/('branch-meta%d.csv'%job))))['mask'])
 q=min(range(1,(N+1)//2),key=lambda b:fittedmaps[b][0]+fittedmaps[N-b][0])
 for name,b in [('same',m),('optimized',q),('none',N)]:
  test=0.;fl=0.;gain=0.
  for z in [b,N-b] if b<N else [b]:
   v,maps=fittedmaps[z];gain+=v/P.p
   pred,d,_,_=P.apply(maps);actual=y[:,task(z,P.p)]
   test+=np.sum((pred-actual)**2)/y.size;fl+=np.sum((d-actual)**2)/y.size
  out.append(dict(job=job,name=name,mask=b,risk=1+gain,int8=test,f64=fl))
put('audit'+str(i),audit);put('late'+str(i),out)
