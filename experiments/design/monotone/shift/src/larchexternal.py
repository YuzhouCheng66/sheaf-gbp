from larchline import *
from larchget import P as store, datasets
from collections import defaultdict
from pathlib import Path
import json
WT=['bbeh','bbh','drop','gsm_symbolic','mmlu_pro','paws','race_h']
WN=['gpt-4.1-nano','gpt-4.1-mini','gpt-4.1']+['Qwen/Qwen2.5-'+s+'-Instruct'for s in ['0.5B','7B','72B']]+['allenai/OLMo-2-1124-7B-Instruct','allenai/OLMo-2-1124-13B-Instruct','allenai/OLMo-2-0325-32B-Instruct']+['01-ai/Yi-1.5-'+s+'-Chat'for s in ['6B','9B','34B']]
TF=[['LinearModel','CatBoost','NeuralNetTorch','RandomForest'],['NeuralNetFastAI','LightGBM','XGBoost','ExtraTrees']]
def checked(j,name):
 p=store/(str(j)+'-'+name)
 r=next(z for z in csv.DictReader(open(O/('larch-get%d.csv'%j)))if z['file']==name)
 assert digest(p)==r['sha']
 return p
def panel(k):
 if k<12:
  j=k%6;part=k//6
  m=json.loads(checked(j,'metadata.json').read_text())
  M=np.memmap(checked(j,'pred-test.dat'),dtype=m['dtype'],shape=tuple(m['pred_test_shape']),mode='r')
  keys=[m['models'].index(f+'_r'+str(i)+'_BAG_L1')for f in TF[part]for i in [1,2,3]]
  x=M[keys].T.astype(float);N=len(x)
  legal=((x>=0)&(x<=1)).all(1);x=x[legal]
  a=sets(12)//3;u=(a[:,0]!=a[:,1]).astype(float)
  return dict(k=k,task=datasets[j],panel=part,source='tab',total=N,tokens=-1),np.ascontiguousarray(x),u/u.sum()
 import pyarrow.parquet as pq
 j=k-12;task=WT[j];p=checked(6,'data.parquet')
 data=defaultdict(dict);bad=set()
 for batch in pq.ParquetFile(p).iter_batches(batch_size=65536,columns=['task','subtask','item_id','model','score','input_tokens','output_tokens']):
  if task not in batch.column('task').unique().to_pylist():continue
  import pyarrow.compute as pc
  for r in batch.filter(pc.equal(batch.column('task'),task)).to_pylist():
   if r['model']not in WN:continue
   key=(r['subtask'],r['item_id']);a=WN.index(r['model'])
   if a in data[key] or r['score']not in (0,1):bad.add(key)
   data[key][a]=(r['score'],(r['input_tokens']or 0)+(r['output_tokens']or 0))
 L=[[v[a]for a in range(12)]for key,v in data.items()if key not in bad and len(v)==12]
 assert len(L)>0,(task,len(data),len(bad))
 x=np.asarray(L,float)
 return dict(k=k,task=task,panel=0,source='wild',total=len(data),tokens=x[:,:,1].mean()*2),np.ascontiguousarray(x[:,:,0]),meta(12,2,'views')
def lockmethods(w):
 return [('posterior',0,.1,w),('larger',0,.5,w),('latent',1,.1,w),('frozen',0,0.,1.),('half',0,0.,.5+.5*w)]
def test(k):
 info,x,d=panel(k)
 assert len(x)>1024 and legal(x,d)<1e-9
 print(k,len(x),'ready',flush=True)
 f=store/('ext%d.npy'%k)
 if not f.exists():
  with f.open('xb')as g:np.save(g,x)
 assert np.array_equal(np.load(f),x)
 info['sha']=digest(f)
 data=[]
 for law in ['shuffle','iid']:
  for tape in range(128):
   data.extend(trial(x,d,law,tape,4100000+k*1000+tape,lockmethods,info))
 print(k,'OK',flush=True)
 return data
if __name__=='__main__':
 i,n=map(int,sys.argv[1:3]);save('test'+str(i),[r for j in range(i,19,n)for r in test(j)])
