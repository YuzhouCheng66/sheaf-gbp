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
with open('shift/swe-board.csv')as f:R=list(csv.DictReader(f))
def row(arg):
 i,z=arg;k=z['folder'];assert '/' not in k and '..' not in k
 p=P/f'detail{i}.json'
 a=get(base+urllib.parse.quote(k,safe='')+'/per_instance_details.json',p,8000000)
 if len(a)!=64:return [i,a,'','','']
 d=json.loads(p.read_bytes());q=next(iter(d.values()))
 return [i,a,len(d),' '.join(sorted(q))[:180],' '.join(type(q[k]).__name__ for k in sorted(q))]
with concurrent.futures.ThreadPoolExecutor(max_workers=5)as ex:out=list(ex.map(row,enumerate(R)))
print('statuses',collections.Counter((z[2],z[3],z[4])for z in out),flush=True)
with open('results/shift/quest-details.csv','x')as f:
 w=csv.writer(f);w.writerow('idx sha256 records keys types'.split());w.writerows(out)
