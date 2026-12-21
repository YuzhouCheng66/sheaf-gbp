"""Inspect only the archive's regular file names and sizes, never deserialize it."""
from pathlib import Path
import tarfile,hashlib,csv,urllib.request,shutil
P=Path('private/loom');p=P/'meta.tgz'
urls=['https://zenodo.org/records/12819251/files/data.tgz?download=1','https://zenodo.org/api/records/12819251/files/data.tgz/content']
if not p.exists():
 for url in urls:
  try:
   h=hashlib.md5();g=hashlib.sha256()
   with urllib.request.urlopen(url,timeout=100) as r,p.with_suffix('.part').open('wb') as f:
    for buf in iter(lambda:r.read(1<<20),b''):
     h.update(buf);g.update(buf);f.write(buf)
     if f.tell()>800_000_000:raise ValueError('size')
   print(h.hexdigest(),g.hexdigest())
   assert h.hexdigest()=='9f2d5d6bbf6cf730494e0c29507850c7'
   p.with_suffix('.part').rename(p);break
  except Exception as e:print(type(e),str(e)[:150])
assert p.is_file()
with p.open('rb')as f:
 assert hashlib.file_digest(f,'sha256').hexdigest()=='24de1a3f387ee3787c163981e8ea6bb441f625e4f173158cc6a4316d06f8283e'
rows=[]
with tarfile.open(p,'r|gz') as tf:
 for e in tf:
  if e.isfile() and not e.name.startswith('.') and not Path(e.name).name.startswith('.'):
   rows.append((e.name,e.size))
  elif e.isfile() and e.name.startswith('./') and not Path(e.name).name.startswith('.'):rows.append((e.name[2:],e.size))
  assert len(rows)<200000
print(len(rows),sorted(rows,key=lambda x:-x[1])[:9])
with Path('results/shift/loom-meta.csv').open('x') as f:
 w=csv.writer(f);w.writerow(['files','bytes']);w.writerow([len(rows),sum(v for _,v in rows)])
with (P/'meta-list.csv').open('x')as f:csv.writer(f).writerows(rows)
