from pathlib import Path
import urllib.request,zipfile,shutil,csv
d=Path('private/field')
d.mkdir(exist_ok=True,parents=True,mode=0o700)
p=d/'hg.zip'
u='https://media.githubusercontent.com/media/romanchereshnev/HuGaDB/e429ddd9504176c7f4d14358451fe5adf34d2c5a/HumanGaitDataBase.zip'
if not p.exists():
 with urllib.request.urlopen(u,timeout=180) as src,p.with_suffix('.media').open('wb') as dst:
  shutil.copyfileobj(src,dst,1024**2)
 with zipfile.ZipFile(p.with_suffix('.media')) as z: print(len(z.namelist()))
 import hashlib
 assert hashlib.sha256(p.with_suffix('.media').read_bytes()).hexdigest()=='26ab06de5aed2eead220358f4d3fee5d0e7e7a79bb67e17657edf9b951daa13c'
 p.with_suffix('.media').rename(p)
with zipfile.ZipFile(p) as z,open('results/shift/field-files.csv','x')as out:
 w=csv.writer(out);w.writerow(['path','size','crc'])
 for f in z.infolist():w.writerow([f.filename,f.file_size,f.CRC])
 fn=next(f for f in z.namelist() if f.lower().endswith('.txt') and 'HuGaDB' in f)
 print(fn)
 with z.open(fn) as src:
  for _ in range(6):
   l=src.readline()
   print(l[:70],len(l.split()))
