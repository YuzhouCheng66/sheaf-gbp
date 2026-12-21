from kelpstrict import Design,bounded,put,info
from kelpuci import load
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier,HistGradientBoostingClassifier
from scipy.special import expit
import numpy as np,io,csv,sys,time
from kelpgetout import array
names=['a9a','ijcnn','covtype','skin','w8a','sensor']
def data(k):
 x,y,h=array(k)
 r=info('getout')[k]
 assert h==r['h'] and len(y)==int(r['n'])
 return x.astype(float),y
def bags(k,seed,N):
 x,y=data(k)
 rng=np.random.default_rng(731056+seed+100*k)
 perm=rng.permutation(len(x))
 assert len(perm)>=5632+N,(k,len(perm),N)
 a=np.r_[perm[:7680],perm[8704:8704+N-3072],perm[7680:8704]]
 x=x[a];y=y[a]
 lo,hi=np.percentile(x[:4096],[.5,99.5],axis=0)
 x=np.clip(x,lo,hi);x=(x-x[:4096].mean(0))/np.maximum(x[:4096].std(0),1.e-8)
 cols=[]
 for v,m in enumerate([2048,3072,4096]):
  for f in range(4):
   r=330000+(24+k+seed*6)*100+10*v+f
   ia=np.random.default_rng(r).permutation(4096)[:m]
   model=[LogisticRegression(max_iter=300),ExtraTreesClassifier(n_estimators=48,min_samples_leaf=3,random_state=r,n_jobs=1),HistGradientBoostingClassifier(max_iter=60,max_leaf_nodes=15,random_state=r),KNeighborsClassifier(n_neighbors=19,algorithm='brute',n_jobs=1)][f]
   model.fit(x[ia],y[ia])
   cols.append(model.predict_proba(x[4096:])[:,1])
 return x[4608:],y[4608:],np.stack(cols,1)
from kelpout import teachers
from sklearn.neighbors import KNeighborsClassifier
from pathlib import Path
import hashlib
D=Path('private/fern')
D.mkdir(exist_ok=True,parents=True)
def put(tag,rows):
 with open('results/shift/fern-'+tag+'.csv','x')as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def digest(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def identity(j):return dict(task=names[j%6],seed=(j//6)%4,law='views'if j<24 else 'bags')
def cache(j):return D/('panel%d.npz'%j)
def make(j):
 k=j%6;seed=(j//6)%4;clock=time.perf_counter()
 X,y,p=(teachers if j<24 else bags)(k,seed,9216)
 assert p.shape==(10752,12) and X.shape[0]==len(y)==10240
 assert np.isfinite(X).all()and np.isfinite(p).all() and p.min()>=0 and p.max()<=1
 path=cache(j)
 with path.open('xb')as f:np.savez(f,x=X,y=y,p=p)
 print(j,'ok',flush=True)
 return dict(**identity(j),j=j,sha=digest(path),features=X.shape[1],sec=time.perf_counter()-clock)
def fetch(j):
 path=cache(j)
 with open('results/shift/fern-panels%d.csv'%(j%10))as f:
  r=next(r for r in csv.DictReader(f)if int(r['j'])==j)
 assert digest(path)==r['sha']
 with np.load(path)as u:return u['x'],u['y'],u['p']
if __name__=='__main__':
 i,n=map(int,sys.argv[1:])
 put('panels'+str(i),[make(j)for j in range(i,48,n)])
