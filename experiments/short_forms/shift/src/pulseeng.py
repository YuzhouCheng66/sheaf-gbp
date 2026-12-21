from pathlib import Path
import urllib.request as url,csv,hashlib,os,time
P=Path('private/pulse');P.mkdir(exist_ok=True);R=Path('results/shift')
def get(name,links,size=None,expected=None):
 file=P/name
 stage=file.with_suffix('.part')
 if not file.exists():
  for site in links*2:
   try:
    with url.urlopen(site,timeout=150)as r,stage.open('wb')as f:
     for block in iter(lambda:r.read(1<<20),b''):
      f.write(block)
      if f.tell()>1200000000:raise ValueError('size')
     s=r.headers.get('Content-Length')
     assert s is None or f.tell()==int(s)
     if size:assert f.tell()==size
     assert f.tell()>100000
    stage.rename(file);break
   except Exception as e:print(type(e),str(e)[:90],flush=True);time.sleep(2)
 h=hashlib.sha256()
 with file.open('rb')as f:
  for block in iter(lambda:f.read(1<<20),b''):h.update(block)
 print(name,file.stat().st_size,h.hexdigest(),flush=True)
 if expected:assert h.hexdigest()==expected
 return file
f=get('eng.csv',['https://osf.io/download/gw8fx/'],351124092,'ce2d86debcd1b8355d3ffdcddcd661e4964ab710e84e4d638512fb578883a4f7')
with f.open(encoding='latin1')as s:header=next(csv.reader(s))
print(len(header),header[:9],flush=True)
with (R/'pulse-eng.csv').open('x')as z:
 w=csv.writer(z);w.writerow(['j','var'])
 for i,name in enumerate(header):w.writerow([i,name])
