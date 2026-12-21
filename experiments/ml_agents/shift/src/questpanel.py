"""Construct the locked train/test arrays. No scoring."""
from pathlib import Path
import csv,numpy as np,hashlib,json,collections
import pyarrow.parquet as pq
P=Path('private/quest');S=P/'swe';R=Path('results/shift')
def load(f):
 with open(f)as g:return list(csv.DictReader(g))
def verify(p,z):assert hashlib.sha256(p.read_bytes()).hexdigest()==z['sha256']
def save(tag,ix,train,test,C,D,repo,keys,idx,labels,price,calls,form):
 n,p=train.shape
 assert n==64 and test.shape[1]==p==len(keys) and len(repo)*8==p
 assert np.isin(train,[0,1]).all() and np.isin(test,[0,1]).all()
 assert not set(idx[:n])&set(idx[n:]) and len(np.unique(idx))==len(idx)
 base=P/f'{tag}{ix}'
 with Path(str(base)+'-train.npz').open('xb') as f:
  np.savez(f,Y=train.astype('u1'),C=C,T=D,repo=repo,key=keys,train=idx[:n],form=form)
 with Path(str(base)+'-test.npz').open('xb') as f:
  np.savez(f,Z=test.astype('u1'),ids=idx[n:],cost=price,api=calls)
 out.append([tag,ix,len(test),len(C),len(D),' '.join(map(str,C)),' '.join(map(str,D)),labels,' '.join(map(str,form)),np.sum(np.abs(np.array(keys).reshape(-1,8).sum(1))<8),hashlib.sha256(Path(str(base)+'-train.npz').read_bytes()).hexdigest(),hashlib.sha256(Path(str(base)+'-test.npz').read_bytes()).hexdigest()])
out=[];names=collections.defaultdict(list)
for z in load('shift/prompt-files.csv'):names[z['name'].split('/')[0]].append(z)
for b,t in enumerate(sorted(names)):
 f=sorted(names[t],key=lambda z:z['name']);assert len(f)==15
 rand=np.random.default_rng(920461+b)
 g=rand.permutation(15);C,T=np.sort(g[:8]),np.sort(g[8:]);W=rand.permutation(100)[:8]
 Y=[]
 for z in f:
  p=P/z['name'];verify(p,z)
  tab=pq.read_table(p,use_threads=False)
  assert tab.num_rows==100 and tab.column_names==['example_'+str(j)for j in range(tab.num_columns)]
  Y.append(np.stack([v.to_numpy()[W]for v in tab.columns],0))
 X=np.concatenate(Y,1);idx=rand.permutation(len(X))
 save('llm',b,X[idx[:64]],X[idx[64:]],C,T,np.zeros(15,int),np.ones(120),idx,t,[],[],W)
print('llm',len(out),sum(z[2]for z in out),flush=True)
q=sorted(pq.read_table(S/'tasks.parquet',columns=['instance_id','repo','difficulty']).to_pylist(),key=lambda z:z['instance_id'])
assert len(q)==500
rand=np.random.default_rng(921901);seq=[];repo=[];gs=[]
for j,r in enumerate(sorted(set(z['repo'] for z in q))):
 ids=np.array([i for i,a in enumerate(q)if a['repo']==r]);n=len(ids)//8
 if not n:continue
 sel=np.sort(rand.permutation(ids)[:8*n]);short=np.array([q[a]['difficulty']=='<15 min fix'for a in sel])
 a=np.r_[rand.permutation(sel[short]),rand.permutation(sel[~short])]
 seq.extend(a.reshape(8,n).T.ravel());repo.extend([j]*n);gs.extend([r]*n)
assert len(seq)==len(set(seq))==464
g=rand.permutation(58);C,T=np.sort(g[:28]),np.sort(g[28:])
keys=np.array([1. if q[i]['difficulty']=='<15 min fix'else -1. for i in seq])
with (R/'quest-groups.csv').open('x')as f:
 w=csv.writer(f);w.writerow(['group','repo','short','pool','issues'])
 for j,r in enumerate(gs):
  w.writerow([j,r,int(sum(keys[j*8:j*8+8]>0)),'candidate'if j in C else 'target',' '.join(q[i]['instance_id']for i in seq[j*8:j*8+8])])
D=load('shift/swe-board.csv');idx=[];Y=[];prices=[];api=[]
for i,(a,d)in enumerate(zip(load(R/'quest-swe.csv'),load(R/'quest-details.csv'))):
 assert int(a['idx'])==int(d['idx'])==i
 if len(a['sha256'])!=64 and len(d['sha256'])!=64:continue
 if len(a['sha256'])==64:
  p=S/f'{i}.json';verify(p,a);resolved=set(json.loads(p.read_bytes())['resolved'])
  assert resolved<={z['instance_id']for z in q}
  y=[int(z['instance_id'] in resolved)for z in q];money=ncalls=np.full(500,np.nan)
 else:
  p=S/f'detail{i}.json';verify(p,d);r=json.loads(p.read_bytes())
  assert set(r)=={z['instance_id']for z in q}
  rows=[r[z['instance_id']]for z in q]
  y=[int(z['resolved'])for z in rows]
  money=np.array([z['cost']for z in rows],float);ncalls=np.array([z['api_calls']for z in rows],float)
 Y.append(np.array(y)[seq]);prices.append(money[seq]);api.append(ncalls[seq]);idx.append(i)
idx=np.array(idx);Y=np.stack(Y);assert Y.shape==(173,464)
def pack(b,a,c,label):
 save('swe',b,Y[a],Y[c],C,T,np.array(repo),keys,np.r_[idx[a],idx[c]],label,np.array(prices)[c],np.array(api)[c],np.array(seq))
pack(0,np.arange(64),np.arange(64,173),'future')
for j,i in enumerate(range(64,173,24),1):
 old=[k for k in range(i)if D[idx[k]]['date']<D[idx[i]]['date']][-64:]
 pack(j,old,np.arange(i,min(i+24,173)),'rolling')
v=np.random.default_rng(923091).permutation(173);pack(6,v[:64],v[64:],'random')
with (R/'quest-panel.csv').open('x')as f:
 w=csv.writer(f);w.writerow('tag rep m nc nt candidates targets label form mixed trainhash testhash'.split());w.writerows(out)
print('panels',len(out),flush=True)
