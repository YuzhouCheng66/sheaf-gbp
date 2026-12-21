from pathlib import Path
import urllib.request as u,json,hashlib,csv,time
root=Path('private/kelp');root.mkdir(exist_ok=True,parents=True)
def grab(url,cap=24000000):
 for i in range(3):
  try:
   raw=u.urlopen(url,timeout=42).read(cap+1);assert len(raw)<=cap
   return raw
  except Exception:
   if i==2:raise
   time.sleep(2+i)
def put(tag,rows):
 with open('results/shift/kelp-'+tag+'.csv','x')as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def get(z):
 from urllib.parse import quote
 name=z['name'];p=root/z['repo']/name
 assert not name.startswith('/')and '..'not in name
 p.parent.mkdir(exist_ok=True,parents=True)
 b=p.read_bytes()if p.exists()else grab('https://huggingface.co/'+z['repo']+'/resolve/'+z['rev']+'/'+quote(name))
 assert len(b)==int(z['size'])
 sha=hashlib.sha256(b).hexdigest()
 if z['sha']:assert sha==z['sha']
 else:assert hashlib.sha1(('blob %d'%len(b)).encode()+b'\0'+b).hexdigest()==z['blob']
 if not p.exists():
  with p.open('xb')as f:f.write(b)
 return b,sha
if __name__=='__main__':
 rows=[]
 for repo in ['spaces/nvidia/judges-verdict','datasets/allenai/reward-bench-results','datasets/allenai/reward-bench']:
  try:d=json.loads(grab('https://huggingface.co/api/'+repo+'?blobs=true'));rev=d['sha']
  except Exception as ex: print(repo,type(ex).__name__);continue
  for z in d['siblings']:
   name=z['rfilename']
   if 'results'in repo and not(name.startswith('eval-set-scores/')and name.endswith('.json')):continue
   if 'datasets'in repo and not name.endswith(('.parquet','.jsonl','.json')):continue
   if 'spaces'in repo and 'judge_results/'in name and not name.endswith('/trial1.json'):continue
   rows.append(dict(repo=repo,rev=rev,name=name,size=z.get('size',0),sha=z.get('lfs',{}).get('sha256',''),blob=z.get('blobId','')))
 print(len(rows));put('catalog0',rows)
