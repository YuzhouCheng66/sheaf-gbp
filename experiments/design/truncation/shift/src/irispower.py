from irisdetail import *
from irisdata import nested,reorder
def load(j):
 r=list(csv.DictReader(open('results/shift/iris-powerget0.csv')))[j]
 path=Path('private/iris/ETTh'+r['panel']+'.csv')
 assert sha(path)==r['sha']
 with path.open()as f:
  reader=csv.reader(f);head=next(reader)
  assert head[1:7]==['HUFL','HULL','MUFL','MULL','LUFL','LULL']
  x=np.array([[float(v)for v in row[1:7]]for row in reader if row])
 assert np.isfinite(x).all()
 return x[:int(.7*len(x))],x[int(.8*len(x)):]
def fit(j):
 seed=84101+j
 s,a=load(j);_,b=load(1-j)
 mu=s[3:].mean(0);sd=s[3:].std(0)
 def make(p):return p[:-3],(p[3:]-mu)/sd/np.sqrt(6.)
 x,y=make(s);X,V=make(a);Z,W=make(b)
 (_,comp),u,t,cost=nested(x,y,np.vstack([X,Z]),np.vstack([V,W]),seed,[1./3]*3)
 order=reorder(u[:,0],t[:,0],y,np.vstack([V,W]))
 train=order[u[:,0]]
 for p,q,k in [(j,V,t[:len(V),0]),(1-j,W,t[len(V):,0])]:
  w=order[k]
  desc=dict(source=j+1,target=p+1,seed=seed,fit_sec=cost,train=len(y),prior=np.mean((q[1:]**2).sum(1)))
  for r in one(desc,train,w,y,q,seed):
   assert abs(sum(r[k]for k in ['d1','d2','d3'])/3-r['saving'])<1e-8
   yield r
if __name__=='__main__':
 j,N=map(int,sys.argv[1:3])
 puti('power'+str(j),list(fit(j)))
