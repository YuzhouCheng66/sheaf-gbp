from kelpcatalog import *
import numpy as np,collections
import pyarrow.parquet as pq
def check():
 catalog=list(csv.DictReader(open("results/shift/kelp-verdict0.csv")))
 d=[]
 for z in catalog[:16]:
  raw=(root/'spaces/nvidia/judges-verdict'/z['file']).read_bytes()
  assert hashlib.sha256(raw).hexdigest()==z['digest']
  rows=json.loads(raw);d.append([tuple(r[k]for k in ('user_input','response','reference')) for r in rows])
  v=np.array([r.get('nv_accuracy',np.nan)for r in rows],float)
  print(len(rows),len(set(d[-1])),d[-1]==d[0],len(set(v)),np.nanmin(v),np.nanmax(v),np.isfinite(v).sum())
 return d[0]
if __name__=='__main__':
 D=set(check())
 repo='datasets/nvidia/judges-verdict'
 cat=json.loads(grab('https://huggingface.co/api/'+repo+'?blobs=true'))
 out=[]
 for a in cat['siblings']:
  name=a['rfilename'];print(name)
  if not name.endswith(('.jsonl','.parquet','.json')):continue
  z=dict(repo=repo,rev=cat['sha'],name=name,size=a['size'],sha=a.get('lfs',{}).get('sha256',''),blob=a['blobId'])
  b,s=get(z)
  out.append(dict(**z,digest=s))
  if name.endswith('.parquet'):
   data=pq.read_table(root/repo/name).to_pylist();r=data[0]
   print(len(data),list(r),type(r.get('annotations')))
   print('domains',collections.Counter(x.get('dataset_name')for x in data))
   print('keys',list(r['annotations'][0])if isinstance(r.get('annotations'),list)and isinstance(r['annotations'][0],dict)else 'NA')
   print('join',sum(tuple(x.get(k)for k in ['question','gen_answer','gt_answer'])in D for x in data))
 put('human0',out)
