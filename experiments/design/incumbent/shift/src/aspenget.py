from larchget import get
from pathlib import Path
import hashlib,csv,json,os
from concurrent.futures import ThreadPoolExecutor
import pyarrow.parquet as pq
import numpy as np
dest=Path('private/aspen');dest.mkdir(parents=True,exist_ok=True)
rev='312b2fc765628cadbdc6117afee77f76803f2ba1'
repo='madesai/what-ai-benchmarks-actually-measure'
jobs='babi civil_comments data_imputation entity_matching legal_support lsat openbook_qa raft wiki_fact'.split()
models='Qwen_Qwen2-7B-Instruct Qwen_Qwen2-72B-Instruct Qwen_Qwen3-4B-Instruct-2507 Qwen_Qwen3-30B-A3B-Instruct-2507-FP8 google_gemma-2-27b-it google_gemma-3-4b-it google_gemma-3-12b-it google_gemma-3-27b-it mistralai_Mistral-7B-Instruct-v0.2 mistralai_Mistral-Nemo-Instruct-2407 mistralai_Mistral-Small-3.1-24B-Instruct-2503 mistralai_Mistral-Large-Instruct-2411'.split()
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
 t=pq.read_table(p,columns=['item_key']+models,use_threads=False)
 x=np.array([t[i].to_numpy()for i in range(1,13)],float).T
 from collections import Counter
 key=t[0].to_pylist();cnt=Counter(key)
 a=np.array([k is not None and cnt[k]==1 for k in key])
 ok=((x>=0)&(x<=1)).all(1)&a
 return len(x),int(sum(~a)),np.ascontiguousarray(x[ok])
def one(z):
 file=Path(z['path']).name;t=file[:-8]
 assert file.endswith('.parquet')
 url='https://huggingface.co/datasets/'+repo+'/resolve/'+rev+'/scores/'+file
 p=dest/file
 if not p.exists():
  v=get(url)
  assert len(v)==z['size']
  with p.open('xb') as g:g.write(v)
 h=digest(p)
 if 'lfs'in z:assert h==z['lfs']['oid']
 else:assert hashlib.sha1(('blob %d'%z['size']).encode()+b'\0'+p.read_bytes()).hexdigest()==z['oid']
 good=set(models+['item_key'])<=set(pq.read_schema(p).names)
 if good:N,dup,x=read(p)
 else:N,dup,x=pq.ParquetFile(p).metadata.num_rows,-1,np.array([])
 return dict(task=t,url=url,sha=h,bytes=z['size'],N=N,dup=dup,selected=int(good),retained=len(x),binary=int(len(x)>0 and np.isin(x,[0.,1.]).all()))
if __name__=='__main__':
 raw=json.loads(get('https://huggingface.co/api/datasets/'+repo+'/tree/'+rev+'/scores'))
 with ThreadPoolExecutor(max_workers=3)as e:
  rows=list(e.map(one,[z for z in raw if z['path'].endswith('.parquet')]))
 with open('results/shift/aspen-get0.csv','x')as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 print(len(rows),[(r['task'],r['retained'],r['binary']) for r in rows if r['task']in jobs])
