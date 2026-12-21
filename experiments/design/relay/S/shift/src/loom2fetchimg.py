from pathlib import Path
import urllib.request,hashlib,gzip,struct,csv
dest=Path('private/loom2')
rows=[]
for name,urls,hashes in [('mnist',['https://storage.googleapis.com/cvdf-datasets/mnist/','https://ossci-datasets.s3.amazonaws.com/mnist/'],['f68b3c2dcbeaaa9fbdd348bbdeb94873','9fb629c4189551a2d022fa330f9573f3']),
 ('fashion',['https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/','https://fashion-mnist.s3-website.eu-central-1.amazonaws.com/'],['8d4fb7e6c68d591d4c3dfef9ec88bf0d','bef4ecab320f06d8554ea6380940ec79'])]:
 for part,n,h in zip(['train','t10k'],[60000,10000],hashes):
  suf=part+'-images-idx3-ubyte.gz';fn=dest/(name+'-'+suf)
  for url in urls+urls:
   try:
    data=fn.read_bytes() if fn.exists() else urllib.request.urlopen(url+suf,timeout=80).read()
    assert hashlib.md5(data).hexdigest()==h,(len(data),hashlib.md5(data).hexdigest())
    x=gzip.decompress(data)
    assert struct.unpack('>IIII',x[:16])==(2051,n,28,28) and len(x)==16+n*784
    break
   except Exception as e:print(name,part,str(e)[:180],flush=True)
  else:raise RuntimeError('No canonical archive found')
  if not fn.exists():fn.write_bytes(data)
  rows.append(dict(name=name,part=part,n=n,file=str(fn),source=url+suf,sha256=hashlib.sha256(data).hexdigest()))
  print(name,part,len(data),flush=True)
with open('results/shift/loom2-fetchimg.csv','x',newline='')as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
