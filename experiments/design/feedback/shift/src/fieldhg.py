from pathlib import Path
import urllib.request,zipfile,shutil,csv
d=Path('private/field')
d.mkdir(exist_ok=True,parents=True,mode=0o700)
p=d/'hg.zip'
u='https://raw.githubusercontent.com/romanchereshnev/HuGaDB/e429ddd9504176c7f4d14358451fe5adf34d2c5a/HumanGaitDataBase.zip'
if not p.exists():
 with urllib.request.urlopen(u,timeout=180) as src,p.with_suffix('.part').open('wb') as dst:
  shutil.copyfileobj(src,dst,1024**2)
 with zipfile.ZipFile(p.with_suffix('.part')) as z: print(len(z.namelist()))
 p.with_suffix('.part').rename(p)
with zipfile.ZipFile(p) as z,open('results/shift/field-hg.csv','x')as out:
 w=csv.writer(out);w.writerow(['path','size','crc'])
 for f in z.infolist():w.writerow([f.filename,f.file_size,f.CRC])
 fn=next(f for f in z.namelist() if f.lower().endswith('.txt') and 'HGD' in f)
 print(fn)
 with z.open(fn) as src:
  for _ in range(6):
   l=src.readline()
   print(l[:70],len(l.split()))
