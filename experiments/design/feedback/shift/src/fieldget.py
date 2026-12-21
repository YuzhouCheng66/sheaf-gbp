from pathlib import Path
import urllib.request,shutil,zipfile,csv,hashlib
d=Path('private/field')
d.mkdir(exist_ok=True,parents=True,mode=0o700)
file=d/'rd.zip'
u='https://archive.ics.uci.edu/static/public/305/realdisp+activity+recognition+dataset.zip'
if not file.exists():
 with urllib.request.urlopen(u,timeout=240) as src,file.with_suffix('.part').open('wb') as dst:
  shutil.copyfileobj(src,dst,length=1024**2)
 file.with_suffix('.part').rename(file)
with zipfile.ZipFile(file) as z, open('results/shift/field-sources.csv','x') as out:
 w=csv.writer(out); w.writerow(['path','size','crc'])
 for f in z.infolist():
  w.writerow([f.filename,f.file_size,f.CRC])
  if f.file_size>1000000 and 'subject1_' in f.filename:
   with z.open(f) as src:
    print(f.filename,[line.split()[:2] for line in [src.readline()for _ in range(4)]],len(src.readline().split()))
 print(z.namelist()[:6],len(z.namelist()))
