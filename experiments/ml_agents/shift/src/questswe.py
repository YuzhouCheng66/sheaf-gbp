"""Read only the task metadata and collect fixed public results. No project code, patches, or trajectories."""
from pathlib import Path
import urllib.request,urllib.parse,hashlib,concurrent.futures,csv,time,collections,json
import pyarrow.parquet as pq
P=Path('private/quest/swe');P.mkdir(exist_ok=True,parents=True)
base='https://raw.githubusercontent.com/SWE-bench/experiments/40f164d5b8f1d249bf95a6df8b74b577fd8e519d/evaluation/verified/'
url='https://huggingface.co/datasets/princeton-nlp/SWE-bench_Verified/resolve/c104f840cc67f8b6eec6f759ebc8b2693d585d4a/data/test-00000-of-00001.parquet'
def get(u,p,limit):
 if not p.exists():
  for ii in range(4):
   try:
    with urllib.request.urlopen(u,timeout=40)as r:raw=r.read(limit+1)
    assert len(raw)<=limit
    p.write_bytes(raw);break
   except Exception as e:
    if getattr(e,'code',0)==404:return '404'
    time.sleep(2+ii*4)
  if not p.is_file():return 'error'
 return hashlib.sha256(p.read_bytes()).hexdigest()
pa=P/'tasks.parquet';h=get(url,pa,3000000)
print('metadata',h,flush=True)
X=pq.read_table(pa,columns=['instance_id','repo','difficulty']).to_pylist()
assert len(X)==len(set(z['instance_id']for z in X))==500
with open('results/shift/quest-scope.csv','x')as f:
 w=csv.writer(f);w.writerow(['repo','difficulty','tasks','source'])
 for (r,d),q in sorted(collections.Counter((z['repo'],z['difficulty'])for z in X).items()):w.writerow([r,d,q,h])
with open('shift/swe-board.csv')as f:R=list(csv.DictReader(f))
assert len(set(z['folder'] for z in R))==len(R)==180
def row(arg):
 i,z=arg;k=z['folder'];assert '/' not in k and '..' not in k
 p=P/f'{i}.json'
 a=get(base+urllib.parse.quote(k,safe='')+'/results/results.json',p,8000000)
 if len(a)!=64:return [i,a,'','','']
 d=json.loads(p.read_bytes());v=d.get('per_instance_details',{})
 return [i,a,type(d.get('resolved')).__name__,len(v or {}),' '.join(sorted(d))[:180]]
with concurrent.futures.ThreadPoolExecutor(max_workers=5)as ex:out=list(ex.map(row,enumerate(R)))
print('statuses',collections.Counter(z[2]for z in out),collections.Counter(z[3]for z in out),flush=True)
with open('results/shift/quest-swe.csv','x')as f:
 w=csv.writer(f);w.writerow('idx sha256 field costs keys'.split());w.writerows(out)
