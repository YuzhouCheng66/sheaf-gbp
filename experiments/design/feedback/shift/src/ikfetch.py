from pathlib import Path
import time,urllib.request,hashlib,shutil,zipfile
dir=Path('private/ik')
dir.mkdir(exist_ok=True,mode=0o700)
dest=dir/'dsads.zip'
for url in ['https://archive.ics.uci.edu/static/public/256/daily+and+sports+activities.zip','https://archive.ics.uci.edu/ml/machine-learning-databases/00256/data.zip']:
 if dest.exists():break
 try:
  tmp=dest.with_suffix('.part')
  with urllib.request.urlopen(url,timeout=110) as r,tmp.open('wb') as f:shutil.copyfileobj(r,f,1024*1024)
  with zipfile.ZipFile(tmp) as z:print(url,len(z.namelist()),z.namelist()[:3])
  tmp.rename(dest)
 except Exception as e:print(type(e).__name__,str(e))
assert dest.exists()
print('size',dest.stat().st_size,hashlib.sha256(dest.read_bytes()).hexdigest())
