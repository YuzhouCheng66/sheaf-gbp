"""Separate input panels without emitting raw data or any evaluation scores."""
from pathlib import Path
import numpy as np,pandas as pd,zipfile,csv,hashlib
T=Path('private/form');R=Path('results/shift');out=[]
def writefile(p,**data):
 with p.open('xb') as f:np.savez(f,**data)
for tag,width,maximum in [('five',50,5),('six',240,7)]:
 seed=33121+width
 rng=np.random.default_rng(seed)
 table=[v for v in csv.DictReader(open('shift/form-key.csv')) if v['tag']==tag]
 codes=[v['code'] for v in table];sign=np.array([int(v['key']) for v in table])
 assert len(set(codes))==len(codes)==width and set(sign)=={-1,1}
 assert all(q.endswith(str(t%10+1)) for t,q in enumerate(codes))
 extras=[x+'_E' for x in codes]+['dateload','IPC'] if tag=='five' else []
 with zipfile.ZipFile(T/(tag+'.zip')) as z:
  p=next(k for k in z.namelist() if k.endswith('.csv'))
  with z.open(p) as stream:
   df=pd.read_csv(stream,sep='\t',usecols=codes+extras,encoding='latin-1',low_memory=False)
 count=len(df);y=df[codes]
 keep=(y.ge(1)&y.le(maximum)&(y%1==0)).all(axis=1)
 nvalid=int(keep.sum())
 if tag=='five':
  df['day']=pd.to_datetime(df.dateload,errors='coerce').dt.floor('D')
  keep &= df.IPC.eq(1)&df.day.notna()
  df=df.loc[keep].sort_values('day',kind='stable')
 else:df=df.loc[keep]
 filt=len(df);df=df.drop_duplicates(subset=codes,keep='first').reset_index(drop=True);total=len(df)
 ix=np.arange(total);when=''
 if tag=='five':
  split=df.day.iloc[total//2];when=str(split.date());train=ix[df.day<split];test=ix[df.day>=split]
 else:
  rng.shuffle(ix);train=ix[:total//2];test=ix[total//2:]
 rng.shuffle(train);rng.shuffle(test)
 assert min(len(train),len(test))>=8192,(tag,count,nvalid,filt,total,len(train),len(test))
 masks=np.zeros((32,width),dtype=bool)
 rng=np.random.default_rng(591600+width)
 for a in range(32):
  for g in range(width//10):masks[a,10*g+rng.permutation(10)[:5]]=True
 writefile(T/(tag+'-reserve-mask.npz'),key=sign,masks=masks)
 for folder,pool,per in [('train',train,64),('eval',test,96)]:
  q=pool[8192:8192+per*32]
  assert len(q)==per*32 and len(np.intersect1d(pool[:8192],q))==0
  with np.load(T/(tag+'-'+folder+'.npz')) as old:
   assert np.array_equal(old['A'],df.loc[pool[:8192],codes].to_numpy(dtype='i1'))
  X=df.loc[q,codes].to_numpy(dtype='i1');assert X.shape==(per*32,width)
  values=dict(A=X)
  if tag=='five':
   D=df.loc[q,extras[:width]].to_numpy(dtype=float)
   values['ms']=np.where((D>0)&(D<=60000),D,0.).astype('i4')
  writefile(T/(tag+'-reserve-'+folder+'.npz'),**values)
 out.append(dict(tag=tag,raw=count,valid=nvalid,filtered=filt,unique=total,trainpool=len(train),testpool=len(test),date=when,seed=seed,width=width,blocks=32,train=2048,test=3072,skip=8192,maskseed=591600+width))
 print(out[-1],flush=True)
 del df,y
with (R/'form-reserve.csv').open('x') as f:
 w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
