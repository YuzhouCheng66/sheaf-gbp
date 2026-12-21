"""Offline integrity and independent descriptive-statistic verification. Standard library only."""
import csv,hashlib,statistics,math
from collections import defaultdict
from pathlib import Path
import os
if not __debug__:
 raise RuntimeError("Run this verifier without Python optimization.")
os.chdir(Path(__file__).resolve().parent.parent)
R=Path("results/shift")
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(k):
 with (R/('twig-'+k+'.csv')).open(newline='') as f:yield from csv.DictReader(f)
def check(p):
 for line in Path(p).read_text().splitlines():
  digest,name=line.split('  ',1)
  assert not Path(name).is_absolute() and '..' not in Path(name).parts
  assert sha(name)==digest,name
check('SHA256SUMS')
stages = list(read('verified'))
assert len(stages)==18
for x in stages:
 assert sha(x['manifest'])==x['digest']
 assert len(Path(x['manifest']).read_text().splitlines())==int(x['rows'])==int(x['verified'])
 check(x['manifest'])
grid=defaultdict(dict)
for k,num in dict(syn=9,road=6,fit=8,panel=8,alt=6,width=3,stop=1).items():
 for j in range(num):
  for r in read(k+('' if k=='stop' else str(j))):
   s=int(r['seed'])
   t=r['task']+('N' if s>100000 else 'F' if s>=91700 else '')
   a=r['method']+'_'+r['graph']
   assert s not in grid[t,a]
   grid[t,a][s]=r
   if t.startswith('p0'):
    assert math.isclose(statistics.mean(float(r['b'+str(j)]) for j in range(14)),float(r['mse']),abs_tol=1e-7)
assert sum(map(len,grid.values()))==8653
assert sum(1 for r in read('speed'))==480
assert sum(1 for r in read('stop') if r.get('native_us'))==150
for r in read('speed'):
 x=grid[r['task'],r['name']][int(r['seed'])]
 assert float(x['mse'])==float(r['mse']) and float(r['err'])<1e-5
 x['native_us']=r['native_us']
def compare(x,y):
 assert math.isclose(float(x),float(y),rel_tol=2e-10,abs_tol=1e-11),(x,y)
ns=0
for x in read('summary'):
 d=grid[x['task'],x['model']]
 ids=sorted(d)
 if x['group']=='matched3':ids=ids[:3]
 assert int(x['n'])==len(ids) and list(map(int,x['ids'].split()))==ids
 for field in ['mse','rmse','acc','pop','shifted','msg','hops','us','native_us','graph_s','fit_s','cache_us']:
  col=field[:-2]+'_ms' if field in ('graph_s','fit_s') else field
  vals=[float(d[i][field])for i in ids if d[i].get(field)]
  if vals:
   if col!=field:compare(x[col],1000*statistics.median(vals))
   elif field.endswith('us'):compare(x[col],statistics.median(vals))
   else:compare(x[col],statistics.mean(vals))
  else:assert x[col]==''
 compare(x['traffic'],float(x['msg'])*(4 if x['model'].startswith('sage_')else 8))
 ns+=1
npair=0
for x in read('paired'):
 A,B=[grid[x['task'],x[q]]for q in ('A','B')]
 ids=sorted(A.keys()&B.keys())
 assert len(ids)==int(x['n'])
 delta=[float(B[i]['mse'])-float(A[i]['mse'])for i in ids]
 compare(x['gain_B_minus_A'],statistics.mean(delta))
 assert int(x['positive_pairs'])==sum(v>1e-10 for v in delta) and float(x['low'])<=float(x['high'])
 npair+=1
assert (ns,npair)==(2068,5775)
print("OK: file hashes, 18 stage manifests, 8653 rows, 2068 summaries, 5775 paired mean gains. Intervals require twigreport.py.")
