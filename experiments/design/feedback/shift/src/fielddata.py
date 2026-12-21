"""Read nonoverlapping raw segments on the compute node only."""
from pathlib import Path
from collections import defaultdict
import zipfile,numpy as np,csv,re,sys
i,n=map(int,sys.argv[1:])
root=Path("private/field")
D=defaultdict(list)
stats=defaultdict(lambda:np.zeros(5,dtype=np.int64))
def add(src,u,a,b,t=None):
 if (u-1)%n!=i:return
 step=b*25
 l=len(a)//step
 acc=a[:l*step].reshape(l,25,b,-1,3).mean(axis=2) if l else None
 h=stats[src,u]
 h[:3]+=[1,len(a),l]
 if not l:return
 valid=np.isfinite(acc).all(axis=(1,2,3))
 if t is not None:
  delta=np.diff(t[:l*step].reshape(l,step))
  valid&=(delta.min(1)>0)&(delta.max(1)<=60000)
 h[3:]+=[sum(valid),l-sum(valid)]
 if valid.any():D[src,u].append(acc[valid])
for u in range(i+1,9,n):
 v=np.load('private/ik/s%d.npy'%(u-1),mmap_mode='r')
 add('ds',u,v.reshape(-1,5,9)[:,:,:3],5)
with zipfile.ZipFile(root/'rd.zip')as z:
 for f in sorted(z.namelist()):
  m=re.search(r'subject(\d+)_(ideal|self)\.log$',f,re.I)
  if not m:continue
  u=int(m[1]);src='rd' if m[2]=='ideal' else 'sf'
  if (u-1)%n!=i:continue
  print(f,flush=True)
  with z.open(f)as file:a=np.loadtxt(file,usecols=[0,1]+[2+13*s+j for s in range(9)for j in range(3)])
  add(src,u,a[:,2:],10,np.rint(a[:,0]*1e6+a[:,1]).astype(np.int64))
with zipfile.ZipFile(root/'hg.zip')as z:
 for f in sorted(z.namelist()):
  m=re.search(r'HuGaDB_v1_.*_(\d+)_(\d+)\.txt$',f,re.I)
  if not m or '__MACOSX' in f:continue
  u=int(m[1])
  if (u-1)%n!=i:continue
  with z.open(f)as file:a=np.loadtxt(file,usecols=[6*s+j for s in range(6)for j in range(3)],skiprows=4,ndmin=2)
  add('hg',u,a,12)
with open('results/shift/field-rows%d.csv'%i,'x')as out:
 w=csv.writer(out)
 w.writerow(['data','id','files','frames','blocks','used','drop','locations'])
 for key,counts in sorted(stats.items()):
  v=np.concatenate(D[key]) if D[key] else None
  w.writerow([*key,*counts,0 if v is None else v.shape[2]])
  if v is not None:
   assert len(v)==counts[3]
   np.save(root/('%s%02d.npy'%key),v)
 print(len(D))
