"""Acquire versioned public task archives on CX3. No model calls or deserialization."""
from pathlib import Path
import hashlib,json,time,urllib.request as u,concurrent.futures as cf
p=Path('private/pg')
p.mkdir(exist_ok=True)
def get(url):
 for i in range(4):
  try:
   with u.urlopen(url,timeout=45) as f: return f.read()
  except Exception as e:
   if i==3: raise
   time.sleep(1.+i)
targets=[]
repo='ulab-ai/xRouteBench'
rev='ea4b6e1b29d9a734f55f0a637baf326bad6aa681'
meta=json.loads(get('https://huggingface.co/api/datasets/'+repo+'/revision/'+rev+'?blobs=true'))
assert meta['sha']==rev
for s in meta['siblings']:
  f=s['rfilename']
  if f.split('/')[0] not in ('llm_candidates','llmrouter_generic','timeseries','llmrouter_generic_queries','timeseries_queries') or not f.endswith('.parquet'):continue
  assert not f.startswith('/') and '..' not in f
  targets.append((p/"xroute"/f, 'https://huggingface.co/datasets/'+repo+'/resolve/'+rev+'/'+f,s))
print('target count',len(targets))
def fetch(row):
 local,url,head=row
 b=local.read_bytes() if local.exists() else get(url)
 h=hashlib.sha256(b).hexdigest()
 assert len(b)==head['size']
 if head.get('lfs'):assert h==head['lfs']['sha256']
 else:assert hashlib.sha1(('blob %d'%len(b)).encode()+b'\0'+b).hexdigest()==head['blobId']
 if not local.exists():
  local.parent.mkdir(parents=True,exist_ok=True)
  with local.open('xb') as f:f.write(b)
 return h+'  '+str(local)+'\n'
with cf.ThreadPoolExecutor(max_workers=4) as pool:
 lines=list(pool.map(fetch,targets))
out=Path('results/shift/pg-xdata.sha256')
if out.exists():assert out.read_text()==''.join(lines)
else:
 with out.open('x') as f:f.writelines(lines)
print('verified',len(lines),'bytes',sum(l.stat().st_size for l,u,h in targets))
