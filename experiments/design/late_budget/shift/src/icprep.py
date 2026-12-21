import numpy as np, zipfile,hashlib,csv
from pathlib import Path
D=Path('private/ic'); R=Path('results/shift')
assert hashlib.sha256((D/'mfeat.zip').read_bytes()).hexdigest()=='898a50a7637f1ed5a8cee2493aaa0e7f4d52795c412f59b0969ec7c3046ee7bd'
rng=np.random.default_rng(271828)
y=np.repeat(np.arange(10),200)
fold=np.concatenate([rng.permutation(200)%5 for _ in range(10)])
assert all((np.bincount(y[fold==i])==40).all() for i in range(5))
inputs={};meta=[]
with zipfile.ZipFile(D/'mfeat.zip') as z:
 for key,dim in zip('fou fac kar pix zer mor'.split(),[76,216,64,240,47,6]):
  with z.open('mfeat-'+key) as f:x=np.loadtxt(f)
  assert x.shape==(2000,dim) and np.isfinite(x).all()
  inputs[key]=x
  meta.append([key,dim,len(np.unique(x,axis=0))])
with (D/'views.npz').open('xb') as f:np.savez(f,fold=fold,**inputs)
for i in range(5):
 for tag,a in [('train',y[fold!=i]),('test',y[fold==i])]:
  with (D/f'{tag}{i}.npy').open('xb') as f:np.save(f,a.astype('u1'))
with (R/'ic-data.csv').open('x') as f:csv.writer(f).writerows([['view','dimension','unique'],*meta,['all',649,len(np.unique(np.hstack(list(inputs.values())),axis=0))]])
