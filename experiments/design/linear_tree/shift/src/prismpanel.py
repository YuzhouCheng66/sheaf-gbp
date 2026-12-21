"""Form 57 PromptEval panels and 3+1 tau panels, no fitting or performance evaluation."""
import csv,numpy as np,json,hashlib,collections
from pathlib import Path
import pyarrow.parquet as pq
P=Path('private/prism');D=Path('private/quest');R=Path('results/shift')
def read(f):
 with open(f)as s:return list(csv.DictReader(s))
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
out=[]
def save(t,b,label,X,C,T,n,idx,pr,form,origin,prior,extra):
 assert len(X)>n>0 and np.isin(X,[0,1]).all() and len(set(idx))==len(idx)
 row=dict(tag=t,rep=b,name=label,initial=origin,initialtrain=prior,n=n,test=len(X)-n,d=X.shape[2],form=' '.join(map(str,form)),extras=extra)
 for part,j in [('fit',slice(n)),('eval',slice(n,None))]:
  file=P/f'{t}{b}-{part}.npz'
  with file.open('xb')as f:np.savez(f,X=X[j].astype('u1'),C=C,T=T,cost=pr[j],idx=np.array(idx)[j])
  row[part]=digest(file)
 out.append(row);print(label,n,len(X)-n,extra,flush=True)
teams=read(R/'prism-intake.csv')+read(R/'prism-extra.csv')
for b,name in enumerate(('airline','retail','telecom','banking_knowledge')):
 cols=[z for z in teams if z['domain']==name and int(z['idx'])!=19]
 assert len(cols)==8
 base={};seeds=[]
 for g,z in enumerate(cols):
  p=P/('tau-'+z['idx']+'.csv');assert digest(p)==z['panelhash']
  for a in read(p):
   i=a['task'];j=int(a['trial']);assert 0<=j<4
   if i not in base:base[i]=np.full((8,4,3),np.nan)
   base[i][g,j,0]=float(a['reward']or 'nan')
   base[i][g,j,1]=float(a['agent']or 'nan')+float(a['user']or 'nan')
   base[i][g,j,2]=float(a['seed']or 'nan')
 ok={i for i,x in base.items()if np.isin(x[:,:,0],[0.,1.]).all()}
 if b<3:
  split=json.loads((R/f'prism-{name}.json').read_bytes())
  full={str(i)for i in split['base']};assert full==set(base),(name,len(full),len(base),list(full-set(base))[:3])
  tr={str(i)for i in split['train']};te={str(i)for i in split['test']};assert not tr&te and tr|te==full
  ix=sorted(ok&tr)+sorted(ok&te);n=len(ok&tr);prior=len(tr)
 else:
  if len(ok)<49:print('not enough banking tasks',len(ok));continue
  ix=np.random.default_rng(581203).permutation(sorted(ok)).tolist();n=prior=48
 M=np.stack([base[i]for i in ix]);cost=M[:,:, :,1]
 info=f"same_seeds={int((M[:,:,:,2]==M[:,:1,:,2]).all((1,2)).sum())},fullcost={np.isfinite(cost[n:]).all((1,2)).sum()}"
 save('tau',b,name,M[:,:,:,0],np.arange(4),np.arange(4,8),n,ix,cost,[z['idx']for z in cols],len(base),prior,info)
names=collections.defaultdict(list)
for z in read('shift/prompt-files.csv'):names[z['name'].split('/')[0]].append(z)
for b,t in enumerate(sorted(names)):
 rand=np.random.default_rng(920461+b);g=rand.permutation(15);u=rand.permutation(100)
 X=[]
 for z in sorted(names[t],key=lambda z:z['name']):
  f=D/z['name'];assert digest(f)==z['sha256']
  q=pq.read_table(f,use_threads=False)
  X.append(np.stack([r.to_numpy()[u[:32]]for r in q.columns],0))
 X=np.stack(X,1);idx=rand.permutation(len(X));X=X[idx]
 for j,prefix in [(1,'next'),(2,'third')]:
  for mode,sl in [('train',slice(64)),('test',slice(64,None))]:
   assert np.array_equal(X[sl,:,j*8:j*8+8].reshape(len(X[sl]),-1),np.load(D/f'{prefix}{b}-{mode}.npy'))
 with np.load(D/f'llm{b}-train.npz')as orig:assert np.array_equal(X[:64,:,:8].reshape(64,-1),orig['Y'])
 save('llm',b,t,X[:,:,24:32],np.sort(g[:8]),np.sort(g[8:]),64,idx,np.zeros((len(X),0)),u[24:32],len(X),64,'')
with (R/'prism-panel.csv').open('x')as f:
 w=csv.DictWriter(f,list(out[0]));w.writeheader();w.writerows(out)
