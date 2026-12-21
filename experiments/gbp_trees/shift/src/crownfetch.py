"""Original SST PTB release; process the published labelled trees without any executable content."""
import urllib.request,hashlib,io,zipfile,csv,time,re,numpy as np
from pathlib import Path
R=Path('results/shift');P=Path('private/crown');P.mkdir(exist_ok=True)
url='https://nlp.stanford.edu/sentiment/trainDevTestTrees_PTB.zip'
for attempt in range(4):
 try:
  with urllib.request.urlopen(url,timeout=60)as f:
   b=f.read(16000000)
  z=zipfile.ZipFile(io.BytesIO(b));break
 except Exception as e:
  print(type(e).__name__,str(e)[:100]);time.sleep(2+2*attempt)
else:raise RuntimeError('no SST archive')
sha=lambda x:hashlib.sha256(x).hexdigest()
def parse(line):
 tokens=iter(re.findall(r'\(|\)|[^\s()]+',line));nodes=[]
 def rec():
  t=next(tokens);assert t in '01234'
  a=next(tokens)
  if a=='(':
   left=rec();assert next(tokens)=='(';right=rec()
   tree=[int(t),(left,right),left[2]+right[2]]
  else:tree=[int(t),(),(a.lower(),)]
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
 k=next(k for k in z.namelist()if k=='trees/'+split+'.txt')
 assert z.getinfo(k).file_size<30000000
 body=z.read(k);rows=[];now=set();targetset=set();S=0
 for idx,line in enumerate(body.decode('utf-8').splitlines()):
  tree,nodes=parse(line);now.update(nodes)
  if tree is None:continue
  keep=not any(x[2] in prior for x in tree[:3]);seen=[x[2] in prior for x in tree[3:]]
  rows.append([idx,int(keep),sum(seen)]+[x[0]for x in tree])
  if keep:targetset.add(tree[0][2])
  S+=int(keep)
 prior.update(now);x=np.array(rows,dtype='int32')
 with (P/f'sst-{split}.npy').open('xb')as f:np.save(f,x)
 out.append(dict(split=split,archive=sha(b),member=sha(body),url=url,original=idx+1,eligible=len(x),unseen=S,unique=len(targetset),report_repeat=x[:,2].sum()/len(x)/4))
 print(split,out[-1],flush=True)
with (R/'crown-intake.csv').open('x')as f:
 w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
