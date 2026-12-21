"""Public PromptEval archive. Schema and provenance only."""
from pathlib import Path
import urllib.request,hashlib,concurrent.futures,csv,time,os,sys
import pyarrow.parquet as pq
P=Path('private/quest');P.mkdir(exist_ok=True)
url='https://huggingface.co/datasets/PromptEval/PromptEval_MMLU_correctness/resolve/1639d5ea14c362f6964f260ae81bd903af760187/'
with open('shift/prompt-files.csv') as f:files=list(csv.DictReader(f))
def get(z):
 name=z['name'];p=P/name
 assert '..' not in name and name.count('/')==1 and not name.startswith('/')
 p.parent.mkdir(exist_ok=True)
 if p.exists():assert hashlib.sha256(p.read_bytes()).hexdigest()==z['sha256']
 else:
  for ii in range(5):
   try:
    req=urllib.request.Request(url+name+('' if not ii%2 else '?download=1'),headers={'User-Agent':'SheafAcademicReplay/1.0'})
    with urllib.request.urlopen(req,timeout=40) as r:raw=r.read(int(z['bytes'])+1)
    assert len(raw)==int(z['bytes']) and hashlib.sha256(raw).hexdigest()==z['sha256']
    p.write_bytes(raw);break
   except Exception as e:
    if ii==0:print('retry',name,type(e).__name__,getattr(e,'code',None),flush=True)
    time.sleep([2,5,12,25,1][ii])
  if not p.exists():raise RuntimeError(name)
 f=pq.ParquetFile(p)
 cols=f.schema.names
 return [name,f.metadata.num_rows,len(cols),cols[0],cols[-1],z['sha256']]
s=get(files[0]);print(s,flush=True)
with concurrent.futures.ThreadPoolExecutor(max_workers=6)as ex:
 rows=[]
 for i,q in enumerate(ex.map(get,files)):
  rows.append(q)
  if i%50==0: print('verified',i+1,flush=True)
assert len(rows)==855
with open('results/shift/quest-files.csv','x')as f:
 w=csv.writer(f);w.writerow('path rows columns first last sha256'.split());w.writerows(rows)
