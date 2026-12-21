"""Read archives on CX3 only. No labels/timeseries in public summaries."""
from pathlib import Path
from zipfile import ZipFile
import urllib.request,shutil,hashlib,csv
d=Path('private/jn');d.mkdir(exist_ok=True,parents=True)
out=[]
for name,key in [('old','780/har70'),('src','779/harth')]:
 url='https://archive.ics.uci.edu/static/public/'+key+'.zip'
 file=d/(name+'.zip')
 if not file.exists():
  temp=file.with_suffix('.tmp')
  with urllib.request.urlopen(url,timeout=150) as r,temp.open('wb') as f:
   shutil.copyfileobj(r,f,1024**2)
  with ZipFile(temp) as z:print(name,len(z.namelist()),flush=True)
  temp.rename(file)
 with ZipFile(file) as z:
  names=sorted(k for k in z.namelist() if k.endswith('.csv') and not k.startswith('__MACOSX'))
  print(name,z.namelist()[:6],len(names))
  sha=hashlib.sha256(file.read_bytes()).hexdigest()
  for k in names:
   with z.open(k) as f:
    header=f.readline().decode().strip();row=f.readline().decode().strip()
    print(k,header,','.join(row.split(',')[:1]),len(row.split(',')),flush=True)
   out.append([name,url,sha,k,z.getinfo(k).file_size,header])
with open('results/shift/jn-source.csv','x',newline='') as f:
 w=csv.writer(f);w.writerow('dataset url sha entry bytes cols'.split());w.writerows(out)
