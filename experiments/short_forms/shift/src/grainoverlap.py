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
with (P/'unseen.npz').open('xb')as fp:
 np.savez(fp,unseen=np.array([[k not in old for k in group[64:]]for group in primary]))
with (R/'grain-overlap.csv').open('x')as fp:
 w=csv.writer(fp);w.writerow(['rep','train_old','test_old','test_new'])
 for b,group in enumerate(primary):
  a,b0=group[:64],group[64:];w.writerow([b,len(set(a)&old),len(set(b0)&old),len(set(b0)-old)])
