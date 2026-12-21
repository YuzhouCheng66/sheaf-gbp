from larchget import get,TC,TAB,datasets
from pathlib import Path
import csv,io,json,hashlib,concurrent.futures
P=Path("private/linden");P.mkdir(parents=True,exist_ok=True)
O=Path("results/shift");O.mkdir(parents=True,exist_ok=True)
api='https://huggingface.co/api/datasets/'+TAB+'/tree/'+TC+'/2023_11_14/model_predictions'
base='https://huggingface.co/datasets/'+TAB+'/resolve/'+TC+'/2023_11_14/'
def sha(b):return hashlib.sha256(b).hexdigest()
def save(tag,rows):
 with (O/('linden-'+tag+'.csv')).open('x')as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def names():
 raw=get(base+'task_metadata.csv')
 assert sha(raw)=='d4d822be62c9fefc63bbe8461132298d0be981cb64683d862f66ecc5542bd40c'
 folders={r['path'].split('/')[-1]for r in json.loads(get(api))};assert len(folders)==200
 return sorted(set(r['name']for r in csv.DictReader(io.StringIO(raw.decode()))if float(r['NumberOfClasses']or 0)==2 and 2000<=float(r['NumberOfInstances'])<=50000 and r['name']in folders)-set(datasets))
def fetch(a):
 j,t=a
 assert t not in ('','.','..')and '/'not in t
 sub=t+'/0'
 files=json.loads(get(api+'/'+sub))
 R=dict(j=j,task=t,status='',meta='',test='',size=0)
 def part(s):
  k=next(z for z in files if z['path'].endswith('/'+s))
  p=P/(t+'-'+s)
  data=p.read_bytes()if p.exists()else get(base+'model_predictions/'+sub+'/'+s)
  assert len(data)==k['size']
  if 'lfs'in k:assert sha(data)==k['lfs']['oid']
  else:assert hashlib.sha1(('blob %d'%len(data)).encode()+b'\0'+data).hexdigest()==k['oid']
  if not p.exists():
   with p.open('xb')as f:f.write(data)
  return data
 m=part('metadata.json');z=json.loads(m);R.update(meta=sha(m))
 if len(z['pred_test_shape'])!=2:R['status']='shape'
 elif z.get('problem_type','binary')!='binary':R['status']='problem_type'
 elif not set(cols)<=set(z['models']):R['status']='missing_models'
 else:
  raw=part('pred-test.dat');R.update(test=sha(raw),size=len(raw),status='available')
 print(j,t,R['status'],R['size'],flush=True)
 return R
cols=[f+'_r'+str(i)+'_BAG_L1'for f in ['LinearModel','CatBoost','RandomForest']for i in range(1,5)]
if __name__=='__main__':
 tasks=names();print(len(tasks),tasks,flush=True)
 with concurrent.futures.ThreadPoolExecutor(max_workers=4)as pool:save('get0',list(pool.map(fetch,enumerate(tasks))))
