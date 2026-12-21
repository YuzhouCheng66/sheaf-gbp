"""Mechanistic extrapolation. Hold sensors and task split fixed. Refit nothing."""
from fieldlib import *
i=int(sys.argv[1]);P=Panel(i);I=str(i)
fits=list(csv.DictReader(open(res/('field-fit'+I+'.csv'))))
M=len(P.S)
P.xc.append(np.arange(60*P.m))
H=np.linalg.inv(np.linalg.cholesky(P.R+ridge*np.eye(len(P.R))))
P.H.append(H);P.T.append(H@P.D)
ts=list(P.tests());rows=[];plans=[]
for name in ['bit','late','none','all','allbit']:
 for r in fits:
  if r['name']!={'allbit':'bit','all':'none'}.get(name,name) or r['k']!='1':continue
  a=M if name.startswith('all') else int(r['pair'])
  m=int(r['mask']);y=P.yc[m];c=P.xc[a]
  U,s,V=np.linalg.svd(P.T[a][:,y],full_matrices=False)
  E=P.H[a].T@U;O=s[:,None]*V
  d=4*np.sqrt(P.w@(P.X[:,c]@E)**2)/127
  ks=[1,2,3,4,6,8,12,15,24,30,45,60,90,120]
  for k in ks:
   plans.append(dict(name=name,group=m,k=k,used=min(len(s),k),gain=s[:k]@s[:k]/P.unit))
  for src,u,X,Y in ts:
   f=X[:,c]@E;q=np.rint(f/d).clip(-127,127).astype(np.int8)*d
   for k in ks:
    loss=lambda z:np.mean((z[:,:k]@O[:k]-Y[:,y])**2)*len(y)/P.unit
    rows.append(dict(src=src,id=u,name=name,k=k,group=m,int8=loss(q),f64=loss(f)))
table('sweep'+I,rows);table('slope'+I,plans)
# Exhaustive integer verification of the general resource formula, including indivisible budgets.
proof=[]
for J in range(2,13):
 for B in [1,2,4]:
  for h in range(1,J+1):
   sizes=np.asarray([m for m in itertools.product(range(1+h),repeat=B) if sum(m)<=J])
   for R in [.01,.5,1.,5.,20.]:
    f=lambda x:x*(1-2**(-2*R/np.maximum(1,x)))
    for late in [True,False]:
     r=h if late else min(B*h,J)
     v=f(sizes[sizes.sum(1)<=r]).sum(1).max()
     q,b=divmod(r,B)
     opt=(B-b)*f(q)+b*f(q+1)
     assert abs(v-opt)<1e-10
     proof.append(dict(J=J,h=h,B=B,R=R,late=int(late),brute=v/J,formula=opt/J))
if i==0:table('lemma',proof)
