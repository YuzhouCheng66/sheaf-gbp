"""Original SST PTB release; process the published labelled trees without any executable content."""
import urllib.request,hashlib,io,zipfile,csv,time,re,numpy as np
from pathlib import Path
R=Path('results/shift');P=Path('private/crown');P.mkdir(exist_ok=True)
import pyarrow.parquet as pq
base='https://huggingface.co/datasets/stanfordnlp/sst/resolve/8a7d55ee01d70b8ae53e0b3c66a83b2a6198c2a7/ptb/'
def fetch(split):
 path=P/('ptb-'+split+'.parquet')
 url=base+({'dev':'validation'}.get(split,split))+'/0000.parquet'
 if not path.exists():
  for it in range(3):
   try:
    with urllib.request.urlopen(url,timeout=60)as f:buf=f.read(2500000)
    assert buf[:4]==buf[-4:]==b'PAR1'
    path.write_bytes(buf);break
   except Exception as err:print(type(err).__name__,str(err)[:65]);time.sleep(3+it)
 b=path.read_bytes()
 if split=='train':assert sha(b)=='4e55a3cf2c4de55a121b51af013250841c92f0abf1aae93e289b09df01814144'
 else:
  assert hashlib.sha1(b'blob '+str(len(b)).encode()+bytes([0])+b).hexdigest()=={'test':'02714e38d5a30bd7609536c8d92aa02d776d80f2','dev':'d3e365496f4a9b07c5dbcb268bf0cc10913832f0'}[split]
 X=pq.read_table(path,use_threads=False)['ptb_tree'].to_pylist()
 assert len(X)=={'train':8544,'dev':1101,'test':2210}[split]
 return url,b,('\n'.join(X)+'\n').encode()
sha=lambda x:hashlib.sha256(x).hexdigest()
def parse(line):
 tokens=iter(re.findall(r'\(|\)|[^\s()]+',line));nodes=[]
 def rec():
  t=next(tokens);assert t in '01234'
  a=next(tokens)
  if a=='(':
   left=rec();assert next(tokens)=='(';right=rec()
   tree=[int(t),(left,right),left[2]+right[2]]
  else:
   leaves=[a.lower()]
   for word in tokens:
    if word==')':break
    assert word!='('
    leaves.append(word.lower())
   else:raise ValueError('missing close')
   tree=[int(t),(),tuple(leaves)];nodes.append(tree[2]);return tree
  assert next(tokens)==')'
  nodes.append(tree[2]);return tree
 assert next(tokens)=='(';top=rec();assert next(tokens,None)is None
 Q=[top]
 for u in Q:
  if len(u[1])==2 and all(len(a[1])==2 for a in u[1]):
   l,r=u[1];return [u,l,r,*l[1],*r[1]],nodes
  Q.extend(u[1])
 return None,nodes
out=[];prior=set()
for split in ['train','dev','test']:
 url,b,body=fetch(split);rows=[];now=set();targetset=set();S=0;bad=[]
 for idx,line in enumerate(body.decode('utf-8').splitlines()):
  try:tree,nodes=parse(line)
  except (AssertionError,ValueError,StopIteration):bad.append(idx);continue
  now.update(nodes)
  if tree is None:continue
  keep=not any(x[2] in prior for x in tree[:3]);seen=[x[2] in prior for x in tree[3:]]
  rows.append([idx,int(keep),sum(seen)]+[x[0]for x in tree])
  if keep:targetset.add(tree[0][2])
  S+=int(keep)
 prior.update(now);x=np.array(rows,dtype='int32')
 with (P/f'sst-{split}.npy').open('xb')as f:np.save(f,x)
 out.append(dict(split=split,exceptions=' '.join(map(str,bad)),archive=sha(b),member=sha(body),url=url,original=idx+1,eligible=len(x),unseen=S,unique=len(targetset),report_repeat=x[:,2].sum()/len(x)/4))
 print(split,out[-1],flush=True);assert len(bad)<10
with (R/'crown-intake.csv').open('x')as f:
 w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
