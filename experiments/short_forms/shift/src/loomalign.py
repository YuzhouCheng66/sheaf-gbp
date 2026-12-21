"""Match historical prompts and winner keys without reading any model's score."""
from pathlib import Path
import csv,random,re,collections,pyarrow.parquet as pq,numpy as np
P=Path('private/loom')
rows=pq.read_table(P/'answers.parquet').to_pylist()
print(len(rows),rows[0].keys())
with (P/'winogrande_prompts.csv').open()as f:prompts={int(r['item']):r['prompt'] for r in csv.DictReader(f)}
def norm(x):return ' '.join(x.strip().split()).casefold()
N=len(rows);assert len(prompts)==N==1267
order=list(range(N));random.Random(42).shuffle(order)
correct=[norm(r['sentence'].split('_')[0]+r['option'+str(r['answer'])]) for r in rows]
T=[norm(prompts[j+1].split('\n\n')[-1])for j in range(N)]
counts=collections.Counter(correct)
inverse={p:j for j,p in enumerate(correct)if counts[p]==1}
direct=sum(a==b for a,b in zip(correct,T));harness=sum(correct[o]==a for o,a in zip(order,T))
keep=[inverse.get(t,-1)for t in T]
print(direct,harness,sum(v>=0 for v in keep))
print('first lengths',len(T[0]),len(correct[order[0]]),len(correct[0]),'first-match',T[0]==correct[order[0]])
if harness==N:keep=order
if direct==N:keep=list(range(N))
dups=collections.Counter(keep)
out=np.array([v if dups[v]==1 else -1 for v in keep])
key=np.array([1 if v>=0 and rows[v]['answer']=='1'else -1 if v>=0 else 0 for v in out])
length=np.array([len(prompts[j+1].encode('utf8'))for j in range(N)])
assert all(r['answer'] in ('1','2') for r in rows)
print('unique keep',sum(key!=0),sum(key==1))
with (P/'keys.npz').open('xb')as f:np.savez(f,key=key,idx=out,length=length)
with Path('results/shift/loom-align.csv').open('x')as f:
 w=csv.writer(f);w.writerow('total direct shuffle retained first'.split());w.writerow([N,direct,harness,sum(key!=0),sum(key==1)])
