"""HPC only. Deterministic joint enrollment without estimating any model."""
from pathlib import Path
import csv,collections,numpy as np
P=Path('private/grain');R=Path('results/shift');tags=['arc','gsm8k']
def matrix(file,n):
 out={};bad=set()
 with file.open()as f:
  r=csv.reader(f);assert next(r)==['source','item','correct']
  for name,j,v in r:
   if name not in out:out[name]=bytearray(n)
   i=int(j)-1
   if i<0 or i>=n or v not in ('False','True','0.0','1.0','0','1')or out[name][i]:bad.add(name);continue
   out[name][i]=1+(v in ('True','1.0','1'))
 return {k:bytes(v)for k,v in out.items()if k not in bad and 0 not in v}
def eligible(rows):
 seen=[set()for x in rows];out=[]
 for k in sorted(set.intersection(*(set(q)for q in rows))):
  if any(q[k]in s for s,q in zip(seen,rows)):continue
  out.append(k)
  for v,q in zip(seen,rows):v.add(q[k])
 return out
def uploader(k):return k.split('/')[0].lower()
def bucket(names,rng):
 gg=collections.defaultdict(list)
 for k in names:gg[uploader(k)].append(k)
 out=[];cur=[]
 for i in rng.permutation(sorted(gg)):
  x=gg[i];rng.shuffle(x);cur.extend(x[:min(8,64-len(cur))])
  if len(cur)==64:out.append(cur);cur=[]
 assert sum(len({uploader(k)for k in g})for g in out)==len({uploader(k) for g in out for k in g})
 return out
def held(k):return any(x in k.lower()for x in ('mistral','mixtral'))
data=[matrix(P/(t+'.csv'),n)for t,n in zip(tags,[1172,1319])]
names=eligible(data)
B=bucket(names,np.random.default_rng(351831));N=len(B)//2
print('primary',len(names),N,flush=True)
assert N>=8
primary=[B[i]+B[i+1] for i in range(0,N*2,2)]
H=[k for k in names if held(k)];bad={uploader(k)for k in H}
S=bucket([k for k in names if uploader(k)not in bad],np.random.default_rng(351833))
T=bucket(H,np.random.default_rng(351837))
special=[a+b for a,b in zip(S,T)]
print('sensitivity',len(H),len(S),len(T),len(special),flush=True)
W=bucket(eligible([matrix(Path('private/loom/winogrande.csv'),1267)]),np.random.default_rng(530279))
old=set(sum(W[:len(W)//2*2],[]));assert len(old)==4096
modes={'main':primary,'random':primary,'named':special}
out=[]
for it,tag in enumerate(tags):
 with (P/(tag+'_prompts.csv')).open()as f:
  lengths={int(z['item']):len(z['prompt'].encode())for z in csv.DictReader(f)}
 n=len(lengths);assert set(lengths)==set(range(1,n+1));L=np.array([lengths[i+1]for i in range(n)])
 X=[];test=[];masks=[];lens=[];ix=[]
 for mode,batches in modes.items():
  for b,batch in enumerate(batches):
   rng=np.random.default_rng(1213911+it*1000+b+10000*(mode=='named'))
   I=rng.permutation(n)[:320]
   if mode!='random':I=I[np.argsort(L[I],kind='stable')]
   M=np.zeros(32,bool);M[rng.permutation(32)[:16]]=True
   key=np.tile(np.repeat([1.,-1.],5),32)
   Z=np.frombuffer(b''.join(data[it][k]for k in batch),np.uint8).reshape(128,n)-1
   U=(Z[:,I]==(key>0)).astype(np.uint8)
   a,b0=batch[:64],batch[64:]
   assert not set(map(uploader,a))&set(map(uploader,b0))
   if mode=='named':assert not any(map(held,a))and all(map(held,b0))
   out.append([tag,mode,b,len(ix),len(names),len(set(map(uploader,a))),len(set(map(uploader,b0))),len(old&set(a)),len(old&set(b0)),' '.join(map(str,np.flatnonzero(M)))])
   X.append(U[:64]);test.append(U[64:]);lens.append(L[I]);masks.append(M);ix.append(I)
 for label,V in [('train',X),('test',test)]:
  with (P/f'{tag}-{label}.npz').open('xb')as f:np.savez(f,X=V,lens=lens,mask=masks,index=ix)
with (R/'grain-panel.csv').open('x')as f:
 w=csv.writer(f);w.writerow('tag mode rep idx eligible train_orgs test_orgs old_train old_test candidates'.split());w.writerows(out)
