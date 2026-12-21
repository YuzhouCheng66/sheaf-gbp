from pathlib import Path
import numpy as np,pandas as pd
D=Path('private/ic');R=Path('results/shift')
a=dict(np.load(D/'views.npz'));old=a.pop('fold');fold=old.copy()
y=np.repeat(np.arange(10),200)
_,gid,num=np.unique(np.hstack(list(a.values())),axis=0,return_inverse=True,return_counts=True)
for v in np.flatnonzero(num>1):
 m=np.flatnonzero(gid==v);fold[m]=old[m[0]]
for i in range(10):
 targeted=np.bincount(fold[y==i],minlength=5)
 while targeted.max()>40:
  j=targeted.argmax();k=targeted.argmin()
  s=np.where((y==i)&(fold==j)&(num[gid]==1))[0][0]
  fold[s]=k;targeted[j]-=1;targeted[k]+=1
assert all((np.bincount(y[fold==i])==40).all() for i in range(5))
assert all(len(set(fold[gid==v]))==1 for v in np.unique(gid))
with (D/'groupviews.npz').open('xb') as f:np.savez(f,fold=fold,gid=gid,**a)
# Every split has 40 per class, so sorted label files are unchanged.
pd.DataFrame([dict(groups=len(num),n=len(y),moved=(fold!=old).sum(),duplicate_groups=(num>1).sum(),conflicts=sum(len(set(y[gid==v]))>1 for v in np.flatnonzero(num>1)))]).to_csv(R/'ic-groups.csv',mode='x',index=False)
