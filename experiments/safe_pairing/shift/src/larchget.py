from pathlib import Path
import hashlib,csv,json,sys,urllib.request as u,time,os
P=Path("private/larch")
P.mkdir(exist_ok=True,parents=True)
O=Path("results/shift")
TAB='Tabrepo/tabrepo';WILD='kensho/WILD'
TC='0889d0cec8a962f6df44454b4d9b994ac3c9c5d2';WC='fe90808058cbfe6748ce6d17f1af8e3bc087a681'
datasets=['APSFailure','Amazon_employee_access','Click_prediction_small','MiniBooNE','Run_or_walk_information','electricity']
def get(url):
 for i in range(3):
  try:
   with u.urlopen(u.Request(url,headers={'User-Agent':'research-reproduction/1.0'}),timeout=120) as r:
    a=r.read(190000001)
    assert len(a)<190000001
    return a
  except Exception as err:
   print('attempt',i,type(err).__name__,getattr(err,'code',0),flush=True)
   if i==2:raise
   time.sleep(2**i)
def store(j):
 task=datasets[j]if j<6 else 'WILD'
 prefix='2023_11_14/model_predictions/'+task+'/0/'if j<6 else ''
 path=TAB if j<6 else WILD;rev=TC if j<6 else WC
 base='https://huggingface.co/datasets/'+path+'/resolve/'+rev+'/'+prefix
 if j<6:
  z=json.loads(get('https://huggingface.co/api/datasets/'+path+'/tree/'+rev+'/'+prefix[:-1]))
  r=next(o for o in z if o['path'].endswith('/pred-test.dat'))
  sha=r['lfs']['oid']
 else:sha='a05b82039576b994143f4fc2660dd2f2765099e0442315a18a84c3a945cd4aca'
 out=[]
 for name in (['metadata.json','pred-test.dat'] if j<6 else ['README.md','data.parquet']):
  p=P/(str(j)+'-'+name);url=base+name
  data=p.read_bytes()if p.is_file()else get(url)
  h=hashlib.sha256(data).hexdigest()
  if name.endswith(('.dat','.parquet')):assert h==sha,(h,len(data),sha)
  if not p.is_file():
   with p.open('xb')as f:f.write(data)
  if name=='metadata.json':
   m=json.loads(data);print(j,m.keys(),m['pred_test_shape'],m['models'][:2],flush=True)
  print(task,name,len(data),flush=True)
  out.append(dict(j=j,task=task,file=name,url=url,bytes=len(data),sha=h))
 return out
if __name__=='__main__':
 i=int(sys.argv[1]);rows=store(i)
 with (O/('larch-get%d.csv'%i)).open('x')as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
