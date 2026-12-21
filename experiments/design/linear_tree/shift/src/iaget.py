"""Fetch only the public official UCI archive. No model or task labels."""
from pathlib import Path
import hashlib,zipfile,json,shutil,urllib.request as url
D=Path('private/ia');R=Path('results/shift');D.mkdir(exist_ok=True,parents=True)
src='https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip'
outer=D/'source.zip';inner=D/'signals.zip'
if not outer.exists():
 with url.urlopen(src,timeout=140) as f, (D/'source.part').open('xb') as z:shutil.copyfileobj(f,z)
 (D/'source.part').rename(outer)
with zipfile.ZipFile(outer) as z:
 print(z.namelist()[:8])
 match=[k for k in z.namelist() if k.endswith('UCI HAR Dataset.zip')]
 if len(match)==1:
  with z.open(match[0]) as f,inner.open('xb') as h:shutil.copyfileobj(f,h)
 else:shutil.copyfile(outer,inner)
with zipfile.ZipFile(inner) as z:
 assert z.testzip() is None
 print([k for k in z.namelist() if 'body_acc_x_train.txt' in k])
 assert any(k.endswith('train/Inertial Signals/body_acc_x_train.txt') for k in z.namelist())
def desc(p):return dict(bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
with (R/'ia-source.json').open('x') as f:json.dump(dict(url=src,outer=desc(outer),inner=desc(inner)),f,indent=2)
