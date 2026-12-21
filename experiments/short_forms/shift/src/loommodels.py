from pathlib import Path
import csv,collections,numpy as np
P=Path('private/loom');R=Path('results/shift')
data={};bad=set();n=0
with (P/'winogrande.csv').open()as f:
 for name,j,r in csv.reader(f):
  if name=='source'and j=='item':continue
  n+=1
  if name not in data:data[name]=bytearray(1267)
  i=int(j)-1
  if not 0<=i<1267 or r not in ('True','False') or data[name][i]:bad.add(name);continue
  data[name][i]=1+(r=='True')
rng=np.random.default_rng(530279)
groups=collections.defaultdict(list);seen=set();complete=0
for name in sorted(data):
 u=data[name]
 if name in bad or 0 in u:continue
 complete+=1;v=bytes(u)
 if v in seen:continue
 seen.add(v);groups[name.split('/')[0].lower()].append(v)
ids=rng.permutation(sorted(groups));buckets=[];cur=[]
for i in ids:
 u=groups[i];rng.shuffle(u);cur+=u[:min(8,64-len(cur))]
 if len(cur)==64:buckets.append(cur);cur=[]
N=len(buckets)//2
print('rows sources bad complete unique org batches',n,len(data),len(bad),complete,len(seen),len(groups),N,flush=True)
assert N>=4
Z=np.frombuffer(b''.join(sum(buckets[:2*N],[])),np.uint8).reshape(N,128,-1)-1
with np.load(P/'keys.npz')as a:keys=a['key'];lens=a['length']
assert np.isin(keys,[-1,1]).all()
X=[];lengths=[];mask=[];names=[]
for b in range(N):
 r=np.random.default_rng(843391+b);codes=[]
 for s in [1,-1]:
  J=r.permutation(np.flatnonzero(keys==s))[:160]
  codes.append(J[lens[J].argsort(kind='stable')].reshape(32,5))
 I=np.column_stack(codes).ravel();names.append(I)
 X.append((Z[b][:,I]==(keys[I]==1)).astype(np.uint8));lengths.append(lens[I])
 M=np.zeros(32,bool);M[r.permutation(32)[:16]]=True;mask.append(M)
X=np.array(X)
for label,U in [('train',X[:,:64]),('test',X[:,64:])]:
 with (P/('lm-'+label+'.npz')).open('xb')as f:np.savez(f,X=U,mask=mask,lens=lengths)
with (R/'loom-models.csv').open('x')as f:
 w=csv.writer(f);w.writerow('rep sources invalid complete unique uploaders blocks candidates'.split())
 for b in range(N):w.writerow([b,len(data),len(bad),complete,len(seen),len(groups),N,' '.join(map(str,np.flatnonzero(mask[b])))])
