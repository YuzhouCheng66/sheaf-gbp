"""Fixed public releases. Profile structure only. No text or scores in public outputs."""
from pathlib import Path
import hashlib,urllib.request,time,csv,json,collections,itertools
import pyarrow.parquet as pq
P=Path('private/crown');R=Path('results/shift');P.mkdir(exist_ok=True)
src={'oa':'https://huggingface.co/datasets/OpenAssistant/oasst1/resolve/fdf72ae0827c1cda404aff25b6603abec9e3399b/data/',
'prm':'https://media.githubusercontent.com/media/openai/prm800k/7ecc794703b2877f63226f2477a49b34f9b25163/prm800k/data/'}
files=[('oa','train-00000-of-00001-b42a775f407cee45.parquet',39516251,'bbfadf5ed1278ba2208c837fdcad865adf65f5df55d80abadab2745db13fcb5e'),
('oa','validation-00000-of-00001-134b8fd0c89408b6.parquet',2080179,'24002597bb13a7edd42d92f773762f25e285f72c31a70449393d0ded1dc7b416'),
('prm','phase1_train.jsonl',7900236,'e9da6a73f827ffb9a8c0dc644c541d34ed76b3d4d1e4896ff5f7b37ddf5ae34d'),
('prm','phase1_test.jsonl',829105,'f4b3bc5b095e45c816453dc4d748b755c680d61d55f9895d929a335b487c727d')]
def digest(b):return hashlib.sha256(b).hexdigest()
def read(s,name,N,h):
 f=P/name
 if not f.exists():
  for i in range(3):
   try:
    with urllib.request.urlopen(src[s]+name,timeout=75)as g:b=g.read(N+1)
    assert len(b)==N and digest(b)==h,(len(b),digest(b));f.write_bytes(b);break
   except Exception as err:print(type(err).__name__,str(err)[:80]);time.sleep(3+i)
 assert f.stat().st_size==N and digest(f.read_bytes())==h
 return f
def quality(r):
 a=r['labels']
 if not a:return None
 if isinstance(a,list):return next((v['value'] for v in a if v['name']=='quality'),None)
 return dict(zip(a['name'],a['value'])).get('quality')
def oa(f):
 rows=pq.read_table(f,columns=['message_id','parent_id','message_tree_id','role','labels'],use_threads=False).to_pylist()
 roots={};sons=collections.defaultdict(list);qs={}
 for r in rows:
  u,v,t=r['message_id'],r['parent_id'],r['message_tree_id']
  if v is None:roots[t]=u
  else:sons[v].append(u)
  qs[u]=quality(r)
 stats=collections.Counter()
 for k,u in roots.items():
  if qs[u] is None:continue
  ch=[v for v in sons[u]if qs.get(v)!=None]
  stats[len(ch)]+=1
 return len(rows),set(roots),stats
def pid(r):return digest(' '.join(r['question']['problem'].split()).encode())
def cand(r):
 for x in r['label']['steps']:
  z=x.get('completions')or []
  if len(z)>1 and all(u.get('rating') in [-1,0,1]for u in z):yield z
def prm(f):
 q=set();stats=collections.Counter();n=0
 for l in f.open():
  r=json.loads(l);n+=1;q.add(pid(r))
  h=[len(z)for z in cand(r)]
  stats[max(h,default=0)]+=1
 return n,q,stats
def main():
 old={};out=[]
 for k in [2,3,0,1]:
  a=files[k];s,name,n,h=a;f=read(*a)
  N,Q,H=(oa if s=='oa'else prm)(f)
  row=dict(idx=k,archive=s,url=src[s]+name,bytes=n,sha=h,n=N,units=len(Q),overlap=len(Q&old.get(s,set())),distribution=json.dumps(sorted(H.items())))
  old[s]=Q;out.append(row);print(row,flush=True)
 with (R/'crown-agent.csv').open('x')as f:
  w=csv.DictWriter(f,list(out[0]));w.writeheader();w.writerows(out)
if __name__=='__main__':main()
