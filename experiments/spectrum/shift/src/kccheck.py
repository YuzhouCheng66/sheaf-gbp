"""Shared standard-library table and receipt checks used by PRISM."""
import csv,io,math,sys,hashlib,statistics as st
from pathlib import Path
from collections import defaultdict,Counter
if not __debug__:raise RuntimeError("Enable assertions")
root=Path("results/shift")
def path(t):return root/(t+'.csv')
def read(t):
 with path(t).open() as f:return list(csv.DictReader(f))
def mean(L,k):return st.mean(float(z[k]) for z in L)
def check(x,y):
 assert math.isclose(float(x),float(y),rel_tol=1.e-9,abs_tol=1.e-12),(x,y)
def save(name,L):
 assert L
 b=io.StringIO();w=csv.DictWriter(b,fieldnames=L[0]);w.writeheader();w.writerows(L)
 if '--write' in sys.argv:path(name).write_bytes(b.getvalue().encode())
 else:
  H=read(name);assert len(H)==len(L)
  for x,y in zip(H,L):
   assert set(x)==set(y)
   for k,v in y.items():
    if isinstance(v,float):check(x[k],v)
    else:assert str(v)==x[k],(k,x[k],v)
def hashes(tag):
 pub=private=0;locked=set()
 # Split JSONs are unmodified upstream inputs. Their hashes remain in the original manifest.
 external={root/('prism-'+k+'.json') for k in ('airline','retail','telecom')}
 omitted=set()
 for m in sorted(root.glob(tag+'-*.sha256')):
  for row in m.read_text().splitlines():
   h,f=row.split(None,1);p=Path(f)
   assert len(h)==64 and not p.is_absolute() and '..' not in p.parts
   if p in external and not p.exists():omitted.add(p);continue
   if f.startswith('private/'):private+=1;continue
   assert hashlib.sha256(p.read_bytes()).hexdigest()==h,(m,p)
   pub+=1;locked.add(p)
 assert pub+len(omitted)==137 and private==153
 print(tag,'verified public / omitted split files / archived arrays',pub,len(omitted),private)
 return locked
def acct(tag):
 def sec(s):
  h,m,s=map(int,s.split(':'));return h*3600+m*60+s
 rows=read(tag+'-jobs')
 J=[x for x in rows if x['job_state']=='F']
 print(tag,'jobs',Counter((x['job_state'],x['Exit_status']) for x in rows),'CPU hours',sum(sec(j['cput']) for j in J)/3600,
       'reserved',sum(sec(j['walltime'])*int(j['select'].split(':')[0])*int(j['select'].split('ncpus=')[1].split(':')[0]) for j in J)/3600)
 return rows
