"""Only separates fresh template slots. No score computations."""
from pathlib import Path
import csv,hashlib,numpy as np,pyarrow.parquet as pq,collections
P=Path('private/quest');R=Path('results/shift')
def read(f):
 with open(f)as g:return list(csv.DictReader(g))
names=collections.defaultdict(list)
for z in read('shift/prompt-files.csv'):names[z['name'].split('/')[0]].append(z)
out=[]
for b,t in enumerate(sorted(names)):
 rand=np.random.default_rng(920461+b);g=rand.permutation(15);u=rand.permutation(100);a,v=u[:8],u[16:24]
 assert not set(a)&set(v)
 X=[]
 for z in sorted(names[t],key=lambda z:z['name']):
  f=P/z['name'];assert hashlib.sha256(f.read_bytes()).hexdigest()==z['sha256']
  q=pq.read_table(f,use_threads=False)
  X.append(np.stack([r.to_numpy()[u[:24]]for r in q.columns],0))
 X=np.stack(X,1);idx=rand.permutation(len(X));X=X[idx]
 row=[b,t,' '.join(map(str,a)),' '.join(map(str,v))]
 for mode,J in [('train',slice(64)),('test',slice(64,None))]:
  with np.load(P/f'llm{b}-{mode}.npz')as old:
   X0=X[J,:,:8].reshape(len(X[J]),-1)
   assert np.array_equal(X0,old['Y' if mode=='train' else 'Z'])
   if mode=='train':
    assert np.array_equal(old['form'],a)and np.array_equal(old['C'],np.sort(g[:8]))
  Y=X[J,:,16:24].reshape(len(X[J]),-1)
  assert np.isin(Y,[0,1]).all()
  assert np.array_equal(np.load(P/f'next{b}-{mode}.npy'),X[J,:,8:16].reshape(len(Y),-1))
  f=P/f'third{b}-{mode}.npy'
  with f.open('xb')as fd:np.save(fd,Y.astype('u1'))
  row.append(hashlib.sha256(f.read_bytes()).hexdigest())
 out.append(row)
with (R/'quest-third.csv').open('x')as g:
 w=csv.writer(g);w.writerow('rep subject original reserved train test'.split());w.writerows(out)
print('reserved',len(out))
