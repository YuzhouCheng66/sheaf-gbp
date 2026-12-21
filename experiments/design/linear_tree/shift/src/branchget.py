"""Download the open SARCOS standard split. Only hashes leave the compute node."""
import numpy as np,urllib.request,hashlib,csv,io
from pathlib import Path
from scipy.io import loadmat
root=Path('private/branch');root.mkdir(parents=True,exist_ok=True)
values=[];arrays=[]
for part,n in [('sarcos_inv',44484),('sarcos_inv_test',4449)]:
 for base in ['https://gaussianprocess.org/gpml/data/','https://www.gaussianprocess.org/gpml/data/','https://gaussianprocess.org/gpml/data/sarcos/','https://raw.githubusercontent.com/SheffieldML/GPy/master/GPy/util/data/','http://www.gaussianprocess.org/gpml/data/']:
  u=base+part+'.mat'
  try:
   with urllib.request.urlopen(u,timeout=25) as response:
    data=response.read(20000000)
   a=loadmat(io.BytesIO(data))[part]
   assert a.shape==(n,28) and np.isfinite(a).all()
  except Exception as e:
   print(u,str(e)[:100],flush=True);continue
  f=root/(part+'.mat')
  if f.exists():assert hashlib.sha256(f.read_bytes()).hexdigest()==hashlib.sha256(data).hexdigest()
  else:f.write_bytes(data)
  arrays.append(a)
  values.append([u,n,hashlib.sha256(data).hexdigest(),str(f)])
  print('ok',part,n,flush=True)
  break
 else:raise RuntimeError(part)
q=set(row.tobytes()for row in arrays[1][:,:21])
dupes=sum(row.tobytes() in q for row in arrays[0][:,:21])
print('dupes',dupes,'test unique',len(q))
with open('results/shift/branch-source.csv','x')as out:
 w=csv.writer(out);w.writerow(['url','rows','sha256','file','dupes','testunique'])
 for x in values:w.writerow(x+[dupes,len(q)])
