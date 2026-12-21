"""Download the public 16PF archive on the cluster and identify public schema. No scoring."""
from pathlib import Path
import csv, zipfile, urllib.request, os, shutil, hashlib
P=Path('private/loom');P.mkdir(exist_ok=True)
R=Path('results/shift')
url='https://openpsychometrics.org/_rawdata/16PF.zip'
p=P/'16PF.zip'
if not p.exists():
 with urllib.request.urlopen(url,timeout=90) as r,p.with_suffix('.part').open('wb')as f:shutil.copyfileobj(r,f)
 assert zipfile.is_zipfile(p.with_suffix('.part'))
 p.with_suffix('.part').rename(p)
assert hashlib.sha256(p.read_bytes()).hexdigest()=='6df53956ac94460fbba80c528681992e590c3f32cb65855b177eae3373019feb'
with zipfile.ZipFile(p) as z:
 with (R/'loom-fetch.csv').open('x') as f:
  w=csv.writer(f);w.writerow(['file','size','sha256'])
  for m in z.infolist():
   if m.is_dir() or '__MACOSX' in m.filename or Path(m.filename).name.startswith('.'):continue
   raw=z.read(m);w.writerow([m.filename,len(raw),hashlib.sha256(raw).hexdigest()])
   print(m.filename,len(raw))
   if m.filename.lower().endswith('.txt'):
    (P/'book.txt').write_bytes(raw)
   elif m.filename.lower().endswith('.csv'):
    (P/'header.txt').write_bytes(raw.splitlines()[0])
