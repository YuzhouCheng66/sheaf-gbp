from ikbase import *
import io,zipfile
with zipfile.ZipFile(ROOT/'dsads.zip') as z:
 for i in range(8):
  x=np.stack([np.loadtxt(io.BytesIO(z.read(f'data/a{a:02d}/p{i+1}/s{k:02d}.txt')),delimiter=',') for a in range(1,20) for k in range(1,61)]).reshape(19,60,125,45)
  assert np.isfinite(x).all()
  np.save(ROOT/f's{i}.npy',x)
  print(i,x.shape)
sums=[];sqs=[]
for i in range(8):
 x=np.load(ROOT/f's{i}.npy')[:,:,:120,:].reshape(-1,45)
 n=len(x)
 sums.append(x.sum(axis=0));sqs.append((x*x).sum(axis=0))
means=[];den=[]
for i in range(8):
 k=np.arange(8)!=i
 m=np.array(sums)[k].mean(axis=0)/n
 means.append(m);den.append(6*np.sqrt(np.array(sqs)[k].mean(axis=0)/n-m*m))
assert np.min(den)>0
np.savez(ROOT/'scale.npz',mean=means,den=den)
np.concatenate([get(i)[:,:2,:120,:] for i in range(8)]).astype('<f8').tofile(ROOT/'root.bin')
print('ready', (ROOT/'root.bin').stat().st_size)
