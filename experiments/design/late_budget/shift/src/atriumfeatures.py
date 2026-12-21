import numpy as np,csv,zipfile,sys,hashlib
from pathlib import Path
D=Path('private/jn')
P=Path('private/atrium');P.mkdir(exist_ok=True)
i,n=map(int,sys.argv[1:])
def put(k,rows):
 with Path('results/shift/atrium-'+k+'.csv').open('x')as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
stats=[]
mapping=np.full(141,-1);mapping[1:9]=[0,0,1,2,2,3,4,5]
def feats(z):
 u=np.concatenate([z,np.linalg.norm(z,axis=2,keepdims=True)],axis=2)
 y=np.diff(u,axis=1);freq=np.abs(np.fft.rfft(u,axis=1)[:,1:])/100
 return np.column_stack([u.mean(1),u.std(1),np.median(u,axis=1),u.max(1),u.min(1),np.abs(y).mean(1),y.std(1),freq.max(1),freq.argmax(1),np.sqrt((freq**2).sum(1)),np.quantile(u,.15,axis=1),np.quantile(u,.85,axis=1)]+[np.mean(u[:,:,a]*u[:,:,b],axis=1)for a,b in [(0,1),(0,2),(1,2)]])
for src,sha,size in [('src','2ab54d6b11467ddbe998dfb60355f9f1ae181b0af7a89e7c78bb7af2cf16b64a',22),('old','5db89b85c1a4f494f51fcc6661eb2ad41dd7efbc4799c776e794c56fb439e5c3',18)]:
 fn=D/(src+'.zip')
 if i==0:
  with fn.open('rb')as f:assert hashlib.file_digest(f,'sha256').hexdigest()==sha
 with zipfile.ZipFile(fn)as z:
  names=sorted(k for k in z.namelist() if k.endswith('.csv') and not k.startswith('__MACOSX'))
  assert len(names)==size
  for j,file in enumerate(names):
   if j%n!=i:continue
   with z.open(file)as f:
    head=f.readline().decode().strip().split(',')
    order=[head.index(k)for k in 'timestamp back_x back_y back_z thigh_x thigh_y thigh_z label'.split()]
    dat=np.loadtxt(f,delimiter=',',usecols=order,dtype=[('t','datetime64[ms]')]+[(a,'f8')for a in 'abcdefg'])
   t=dat['t'];dt=np.diff(t).astype('int64')
   u=np.column_stack([dat[a]for a in 'abcdefg'])
   assert np.isfinite(u).all() and not np.isnat(t).any()
   cuts=np.r_[0,np.flatnonzero((dt<15)|(dt>25))+1,len(t)]
   w=np.concatenate([u[a:a+((b-a)//100)*100].reshape(-1,100,7)for a,b in zip(cuts,cuts[1:])])
   y=mapping[w[:,:,6].astype(int)];good=(y>=0).all(1)
   y=np.stack([(y[good]==a).sum(1)for a in range(6)],axis=1).argmax(1)
   x=np.stack([feats(w[good,:,a:a+3])for a in (0,3)],axis=1)
   split=('val' if j%4==0 else 'train')if src=='src'else 'test'
   with (P/f'{src}{j:02d}.npz').open('xb')as f:np.savez(f,x=x,y=y,j=j,split=split)
   stats.append(dict(split=split,person=j,n=len(y),rejected=int((~good).sum()),nraw=len(t)))
put('windows'+str(i),stats)
