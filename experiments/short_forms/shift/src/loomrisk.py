"""Evaluate independent panels, without treating individual cells as independent."""
from loomplan import *
from loombounds import within
methods='split oas first dense full pool one corr'.split()
def run(b):
 C,T=np.flatnonzero(mask[b]),np.flatnonzero(~mask[b]);X=bits(train[b]);Z=bits(test[b]);y=Z[:,T]
 rows=[]
 for m in methods:
  preds=[];fixed=[];sets=[]
  for n in (64,128,256):
   group=[]
   for Y in np.split(X,len(X)//n):
    M=solve(Y,key,16,m);A=design(M,C,T,40);P=form(M,A,T)(Z)
    group.append(P)
    if n==64:fixed.append(form(M,C[::2],T)(Z));sets.append(A)
   preds.append(np.array(group))
  for tag,F in [('own',preds[0]),('fixed',np.array(fixed))]:
   err=F-y;H=np.square(err).mean(2);R=H.mean();V=F.var(axis=0,ddof=1).mean()
   J=np.mean([np.mean(err[i]*err[j]) for i,j in itertools.combinations(range(4),2)])
   assert abs(J+V-R)<1e-12
   if m=='split':
    if tag=='own':base=H.copy()
    else:basefix=H.copy()
   d,w=within(H-(base if tag=='own'else basefix))
   assert abs(d-H.mean()+(base if tag=='own'else basefix).mean())<1.e-9
   gap=np.mean([len(set(a)-set(bb))for a,bb in itertools.combinations(sets,2)]) if tag=='own'else 0.
   L=[np.mean((p-y)**2) for p in preds[1:]] if tag=='own'else ['','']
   rows.append(dict(rep=b,method=m,policy=tag,R=R,J=J,V=V,delta=d,W=w,change=gap,R128=L[0],R256=L[1]))
 return rows
def kurt(x):
 z=x-x.mean()
 return (z**4).mean()/max(1.e-30,(z**2).mean()**2)
def crossed():
 C,T=np.flatnonzero(mask[-1]),np.flatnonzero(~mask[-1])
 group=bits(old).reshape(-1,64,160);Z=bits(new)
 rows=[]
 for b in range(c.rank,len(group),c.size):
  pair=[]
  for m in ('split','oas'):
   M=solve(group[b],key,16,m);A=design(M,C,T,40)
   pair.append(np.mean((form(M,A,T)(Z)-Z[:,T])**2,axis=1))
  rows.append((b,pair))
 parts=c.gather(rows,root=0)
 if c.rank:return
 L=np.array([z for _,z in sorted(sum(parts,[]))]);H=L[:,1]-L[:,0];B,m=H.shape
 row=H.mean(1);col=H.mean(0);X=H-row[:,None]-col[None,:]+H.mean()
 si=np.sqrt(np.linalg.eigvalsh(X@X.T)[-1]/((B-1)*(m-1)))
 publish('cross',[dict(B=B,m=m,ours=L[:,0].mean(),other=L[:,1].mean(),delta=H.mean(),sr=row.std(ddof=1),sc=col.std(ddof=1),si=si,row_kurt=kurt(row),col_kurt=kurt(col))])
if __name__=='__main__':
 try:
  train,old,mask,key=panel();test,new,v,_=panel('eval')
  assert np.array_equal(v,mask)
  collect('risk',range(len(train)),run)
  crossed()
 except BaseException:traceback.print_exc();c.Abort(1)
