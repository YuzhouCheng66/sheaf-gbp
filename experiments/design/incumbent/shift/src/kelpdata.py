from kelpcatalog import *
import numpy as np
from itertools import combinations
from functools import lru_cache
R=Path("results/shift")
def digest(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def seeds(g):
 return np.array([int(hashlib.sha256(('kelp-42|'+str(v)).encode()).hexdigest(),16)%2 for v in g])
def verify():
 for tag in ['pg-input','pg-mask','hs-input']:
  for s in (R/(tag+'.sha256')).read_text().splitlines():
   h,p=s.split(None,1);assert digest(p)==h
@lru_cache(None)
def pg(t,role):
 p=Path('private/pg/fixed')
 info=json.loads((R/'pg-panel.json').read_text());keys=info[t]['models']
 ix=[keys.index(k)for k in info['he']['models']]
 assert len(ix)==6
 d=np.load(p/(t+role+'.npz'));x=d['x'][:,ix].astype(float);g=d['group']
 y=d['y']if role=='A' else np.load(p/(t+'Y.npz'))['y']
 if t=='tq':
  k=np.load(p/(t+role+'-keep.npy'))
  x,y,g=x[k],y[k],g[k]
 return x,y.astype(float).reshape(-1),g,None
@lru_cache(None)
def hr(t,role):
 p=Path('private/hs/fixed')
 d=np.load(p/(t+role+'-x.npz'));y=np.load(p/(t+role+'-key.npz'))['y']
 if t=='hs':
  meta=json.loads((R/'hs-split.json').read_text())
  ix=[i for i,j in enumerate(meta['hs']) if j in {'Claude-3.5-Haiku','GPT-4o','Gemini-1.5-Flash','Gemini-1.5-Flash-8b','Gemini-1.5-Pro','Gemma-2-27B','Llama-3.3-70B','Mistral-7B-v0.3'}]
  assert len(ix)==8 and not d['null'][:,ix].any()
  cost=None
 else:
  ix=np.arange(0,20,2)
  cost=np.stack([d[k][:,ix]for k in ['t','tok']],axis=-1)
 return d['x'][:,ix].astype(float),y.astype(float).reshape(-1),d['group'],cost
def jobs():
 return [(a,b)for a in ['mm','tq','he']for b in ['mm','tq','he']]+[(t,t+z)for t,m in [('dl','HMP'),('hs','HE')]for z in m]
def pairdata(a,b):
 if a in ['dl','hs']:
  train=hr(a,'A');test=hr(a,b[-1])
 else:train=pg(a,'A');test=pg(b,'X')
 if b not in ['dlM','dlP']:assert not set(train[2])&set(test[2])
 for x,y,g,_ in [train,test]:
  assert x.ndim==2 and len(x)==len(g)==len(y)and np.isfinite(x).all()and np.isfinite(y).all()
  assert abs(x).max()<=1 and abs(y).max()<=1
 return train,test
def jobid(a,b):return 10000+int(hashlib.sha256((a+'-'+b).encode()).hexdigest()[:6],16)
