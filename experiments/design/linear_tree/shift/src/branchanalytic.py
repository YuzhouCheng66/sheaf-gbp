"""Analytic, draw-free check. No dependency on sampled outcomes."""
from branchwindows import *
from loom2probe import _records,_load
sh,n=map(int,sys.argv[1:])
rows=[]
for kind in ['prompt','tau']:
 for i,row in enumerate(_records(kind)):
  if i%n!=sh:continue
  a,c,_,ids=_load(row,'fit');b,cc,_,ii=_load(row,'eval')
  assert not ids&ii and np.array_equal(c,cc)
  if kind=='prompt':a=a[:,c,:];b=b[:,c,:]
  m=a.shape[-1]//2
  for mode,(t,v,y)in enumerate([(a,b,b),(a[:,:,:m],b[:,:,:m],b[:,:,m:])]):
   mu=t.mean((0,2));Y=t.mean(2);eps=(Y*(1-Y)).mean(0)
   s=np.maximum(.01,eps)**.5;Z=(Y-mu)/s;K=Z.T@Z/len(t)
   a1,Q=np.linalg.eigh(K);a1=a1[::-1];Q=Q[:,::-1];l=np.maximum(.001,a1)
   P=Q/s[:,None];J=Q.T*s
   p=v.mean(2);z=(p-mu)@P;r=(y.mean(2)-mu)@P
   D=P.T@np.diag((p*(1-p)).mean(0))@P
   for shape,gs in [('equal',[2]*4),('skew',[5,1,1,1])]:
    def log(name,k,A):
     H=z@sum(A)-r
     E=H.T@H/len(z)+sum(x.T@D@x for x in A)
     rows.append(dict(kind=kind,unit=row['name'],mode=mode,topo=shape,name=name,k=k,mse=np.trace(E)/8,raw=np.trace(J.T@E@J)/8,base=np.mean(r*r),gain=np.mean(r*r)-np.trace(E)/8))
    info,S=basis_model(l,gs)
    for j,(method,x)in enumerate(S):
     M,*_,f=codec(l,gs,x)
     for k in ([j-3]if j>=4 else range(1,5)):
      A=np.zeros((8,8,8))
      A[:,:,:k]=M.T[:,:,None]*(M[:k].T*f[:k])[:,None,:]
      log(method,k,A)
    for k in range(1,5):
     log('pack',k,[np.diag(l/(1+k*l))]*k)
     log('all',k,[np.diag(l/(1+8*l))]*8)
     log('naive',k,[np.eye(8)/8]*8)
put('analytic'+str(sh),rows)
