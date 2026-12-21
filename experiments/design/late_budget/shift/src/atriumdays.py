"""Recompute all traffic losses from frozen tables, dropping exactly one time block."""
import numpy as np,sys,hashlib,csv
from pathlib import Path
from atriumsix import R
j,n=map(int,sys.argv[1:])
with open(f'results/shift/atrium-open{j}.csv')as f:old={(r['panel'],int(r['unit']),int(r['rep']),float(r['rho']),r['method']):r for r in csv.DictReader(f)}
blocks=[]
def run(name,unit,fold,rep,t,s,w,Y,V):
 for tag in ('guard','full','mean'):
  r=old[name,unit,rep,t,tag]
  prior=Y.mean(0)
  outcomes=np.array(list(map(int,r['collector'])))[R[int(r['branch'])]]
  P=np.array([float(r['p'+h])for h in '123'])
  base=((V-prior)**2).sum(1);G=[]
  for k in (1,2,3):
   codes=outcomes[s]//(2**(3-k));test=outcomes[w]//(2**(3-k))
   counts=np.bincount(codes,minlength=8)
   sums=np.zeros((8,7));np.add.at(sums,codes,Y)
   scores=sums/np.maximum(1,counts[:,None]);scores[counts==0]=prior
   losses=((V-scores[test])**2).sum(1)
   assert abs(losses.mean()-float(r['l'+str(k)]))<1.e-10
   G.append(base-losses)
  G=np.stack(G);assert abs(min(G.mean(1)/P)-float(r['audit']))<1.e-10
  index=np.arange(len(w))//288
  for a in np.unique(index):
   ok=index!=a;score=min(G[:,ok].mean(1)/P)
   assert ok.sum()>=len(w)-288 and np.isfinite(score)
   blocks.append(dict(panel=name,unit=unit,fold=fold,rep=rep,rho=t,method=tag,day=a,kept=ok.sum(),score=score))
for d,digest in [('04','95a3c9b720fffdb85f0330d09bfab41b0b3cad0ca86c0d7d5f3accacb4ac999a'),('08','e1d03ce74e9fb79149e6e7c37c680214822c4a285baa2f42278cacabcd25c075')]:
 p=Path('private/jo/PEMS'+d+'.npz')
 with p.open('rb')as fh:assert hashlib.file_digest(fh,'sha256').hexdigest()==digest
 X=np.load(p)['data'][:,:,0].astype(float)
 for rep in range(3):
  groups=np.random.default_rng(98600+int(d)+100*rep).permutation(X.shape[1])[:X.shape[1]//6*6].reshape(-1,6)
  for g in range(j,len(groups),n):
   ids=groups[g];a=X[:int(.7*len(X)),ids];b=X[int(.8*len(X)):,ids]
   med=np.median(a[:-3],axis=0)
   def code(x):return (x[:-3]>=med)@(1<<np.arange(6))
   def vals(x):return np.column_stack([x[3:],x[3:].sum(1)])
   mu=vals(a).mean(0);sd=vals(a).std(0)
   for t in ([0.,1.]if rep else [0.,.25,.5,.75,1.]):
    weights=np.sqrt([(1-t)/6]*6+[t])
    run(d,g,0,rep,t,code(a),code(b),(vals(a)-mu)/sd*weights,(vals(b)-mu)/sd*weights)
with open(f'results/shift/atrium-days{j}.csv','x')as fh:
 z=csv.DictWriter(fh,fieldnames=list(blocks[0]));z.writeheader();z.writerows(blocks)
