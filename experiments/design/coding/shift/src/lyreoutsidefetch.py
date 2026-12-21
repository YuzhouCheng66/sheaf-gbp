from pathlib import Path
import csv,hashlib,zipfile,io,urllib.request,time
root=Path('private/lyre');root.mkdir(exist_ok=True,parents=True)
sources=['https://storage.googleapis.com/tensorflow/tf-keras-datasets/jena_climate_2009_2016.csv.zip','https://archive.ics.uci.edu/static/public/360/air+quality.zip','https://archive.ics.uci.edu/static/public/274/sml2010.zip']
out=[]
for j,url in enumerate(sources):
 p=root/('outside%d.zip'%j)
 for attempt in range(3):
  try:
   b=p.read_bytes() if p.exists()else urllib.request.urlopen(url,timeout=40).read(60000000)
   z=zipfile.ZipFile(io.BytesIO(b));print(j,z.namelist()[:8],flush=True)
   f=next(k for k in z.namelist()if k.lower().endswith(('jena_climate_2009_2016.csv','airqualityuci.csv','new-data-1.txt')[j]))
   raw=z.read(f);print(j,repr(raw[:280]),flush=True)
   if not p.exists():p.write_bytes(b)
   out.append(dict(idx=j,url=url,file=f,digest=hashlib.sha256(b).hexdigest(),raw=hashlib.sha256(raw).hexdigest()));break
  except Exception as e:print(type(e).__name__,str(e)[:90],flush=True);time.sleep(2)
 else:raise RuntimeError(j)
with open('results/shift/lyre-external0.csv','x')as f:
 w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
