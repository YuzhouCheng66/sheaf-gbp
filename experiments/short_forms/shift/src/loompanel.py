from pathlib import Path
import csv,hashlib,io,zipfile
import numpy as np
P=Path('private/loom');R=Path('results/shift')
with Path('shift/loom-key.csv').open()as f:items=list(csv.DictReader(f))
assert len(items)==160 and len({r['item']for r in items})==160
key=np.array([int(r['key'])for r in items])
assert np.isin(key,[-1,1]).all() and [int(r['facet']) for r in items]==list(np.repeat(np.arange(16),10))
seen=set();vals=[];cnt=0
with zipfile.ZipFile(P/'16PF.zip')as z:
 raw=z.read('16PF/data.csv')
 assert hashlib.sha256(raw).hexdigest()=='f71027884a7641ead7d054844db809aed5b9cb1db19513cdb60a51440c7006e7'
 rd=csv.reader(io.TextIOWrapper(io.BytesIO(raw),encoding='latin1'),delimiter='\t')
 h=next(rd);ids=[h.index(t['item'])for t in items]
 assert ids==sorted(ids) and ids[-1]==162
 for n,row in enumerate(rd,1):
  if len(row)<=max(ids) or not all(row[i]in ('1','2','3','4','5')for i in ids):continue
  cnt+=1;u=bytes(int(row[i])for i in ids)
  if u in seen:continue
  seen.add(u);vals.append(u)
with zipfile.ZipFile(P/'16PF.zip')as z:note=b'P10'in z.read('16PF/codebook.html')
Y=np.frombuffer(b''.join(vals),np.uint8).reshape(-1,160)
N=len(Y);Y=Y[np.random.default_rng(593761).permutation(N)]
k=min(64,(N-8096)//384);b=min(192,(N-k*384-4000)//64);m=N-k*384-b*64
print(n,cnt,N,k,b,m,note,flush=True)
assert k>=32 and b>=64 and m>=4000
def mask(s):
 g=np.random.default_rng(s)
 t=np.zeros((16,10),bool)
 for j in range(16):t[j,g.permutation(10)[:5]]=True
 return t.ravel()
M=np.stack([mask(472510+i)for i in range(k)]+[mask(122950)])
A=Y[:384*k].reshape(k,384,160);B=Y[384*k:]
for label,x,X in [('build',A[:,:256],B[:64*b]),('eval',A[:,256:],B[64*b:])]:
 with (P/(label+'.npz')).open('xb')as f:np.savez(f,Y=x,X=X,mask=M,key=key)
with (R/'loom-panel.csv').open('x')as f:
 w=csv.writer(f);w.writerow('rep raw complete unique blocks B m p10note candidates'.split())
 for i,u in enumerate(M):w.writerow([i,n,cnt,N,k,b,m,int(note),' '.join(map(str,np.flatnonzero(u)))])
