from pathlib import Path
import numpy as np,pandas as pd,zipfile,csv
P=Path('private/form')
codes=[g+str(j) for g in "RIASEC" for j in range(1,9)]
with zipfile.ZipFile(P/'interest.zip') as z:
 with z.open('RIASEC_data12Dec2018/data.csv') as f:
  df=pd.read_csv(f,sep='\t',encoding='latin-1',usecols=codes,low_memory=False)[codes]
raw=len(df)
df=df[(df.ge(1)&df.le(5)&(df%1==0)).all(axis=1)]
valid=len(df);X=df.drop_duplicates().to_numpy(dtype='i1')
assert len(X)>=32*320
per=np.random.default_rng(863012).permutation(len(X))[:32*320].reshape(32,320)
rng=np.random.default_rng(863013)
mask=np.zeros((32,48),dtype=bool)
for j in range(32):
 for a in range(6):mask[j,8*a+rng.permutation(8)[:4]]=True
for name,arr in [('train',X[per[:,:64]]),('eval',X[per[:,64:]]),('mask',mask)]:
 with (P/('interest-'+name+'.npz')).open('xb') as f:np.savez(f,A=arr)
with open('results/shift/form-partition.csv','x') as f:
 w=csv.writer(f);w.writerow(['tag','raw','valid','unique','blocks','train','eval'])
 w.writerow(['interest',raw,valid,len(X),32,2048,8192])
