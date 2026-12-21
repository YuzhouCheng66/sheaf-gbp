import hashlib,urllib.request,csv,struct,numpy as np,tarfile,io
from pathlib import Path
out=Path('private/loom2');rows=[]
for fn in ['kmnist-train-imgs.npz','kmnist-test-imgs.npz','cifar-10-binary.tar.gz']:
 src=out/fn
 if fn.startswith('kmnist'):
  urls=['https://codh.rois.ac.jp/kmnist/dataset/kmnist/'+fn,'http://codh.rois.ac.jp/kmnist/dataset/kmnist/'+fn]
 else:urls=['https://www.cs.toronto.edu/~kriz/'+fn,'https://cave.cs.toronto.edu/kriz/'+fn]
 for url in urls*2:
  try:
   data=src.read_bytes()if src.exists()else urllib.request.urlopen(url,timeout=90).read()
   if fn.startswith('kmnist'):
    with np.load(io.BytesIO(data))as f:
     x=f['arr_0'];assert x.shape==((60000 if 'train'in fn else 10000),28,28) and x.dtype==np.uint8
   else:assert hashlib.md5(data).hexdigest()=='c32a1d4ab5d03f1284b67883e8d87530'
   if not src.exists():src.write_bytes(data)
   rows.append(dict(file=str(src),source=url,sha256=hashlib.sha256(data).hexdigest(),size=len(data)))
   print(fn,len(data),flush=True);break
  except Exception as e:print(fn,str(e)[:120],flush=True)
 else:print('failed',fn,flush=True)
with open('results/shift/loom2-more.csv','x',newline='')as f:
 w=csv.DictWriter(f,fieldnames=['file','source','sha256','size']);w.writeheader();w.writerows(rows)
