"""Obtain UCI Multiple Features with immutable local files. No model fitting."""
from pathlib import Path
import hashlib,json,zipfile,urllib.request as req,shutil
D=Path("private/ic");D.mkdir(exist_ok=True,parents=True)
R=Path("results/shift");R.mkdir(exist_ok=True,parents=True)
url="https://archive.ics.uci.edu/static/public/72/multiple+features.zip"
f=D/'mfeat.zip'
if not f.exists():
 with req.urlopen(url,timeout=75) as w,(D/'tmp.zip').open("xb") as g:shutil.copyfileobj(w,g)
 (D/'tmp.zip').rename(f)
with zipfile.ZipFile(f) as z:
 assert z.testzip() is None
 print(z.namelist())
 for name in z.namelist():
  if name.lower().endswith(('.names','info','info.txt')):print(z.read(name).decode('latin-1')[:1800])
 with (R/'ic-source.json').open('x') as g:
  json.dump(dict(url=url,sha256=hashlib.sha256(f.read_bytes()).hexdigest(),bytes=f.stat().st_size,names=z.namelist()),g,indent=2)
