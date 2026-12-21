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
import pyreadstat
f=get('st.sav',['https://webfs.oecd.org/sses/INT_01_ST_%282021.04.14%29_Public.sav','https://webfs.oecd.org/sses/INT_01_ST_(2021.04.14)_Public.sav'],expected='293c7c8a82cd259596f46686203003857f800f97ecaf8f2c0007c41e1414eaba')
_,m=pyreadstat.read_sav(str(f),metadataonly=True)
L=[s for s in m.column_names if s.lower()in ('siteid','cohortid','schid','country') or s.startswith('STA_')]
print(m.number_rows,len(L),m.column_names[:8],flush=True)
with (R/'pulse-sav.csv').open('x')as z:
 w=csv.writer(z);w.writerow('n var code'.split())
 for s in L:w.writerow([m.number_rows,s,str(m.variable_value_labels.get(s,''))[:310]])
