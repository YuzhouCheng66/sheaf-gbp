"""Fetch only public checked JSON. Never unpickle an object or execute text."""
from pathlib import Path
import csv,json,hashlib,time,concurrent.futures,threading,urllib.request,urllib.parse,urllib.error
D=Path('private/crown/shop');D.mkdir(exist_ok=True)
R=Path('results/shift')
BASE='https://huggingface.co/datasets/cheesewafer/AgentRM/resolve/92db115e883a9ec8412814da2888e49b9446ba88/'
h=lambda b:hashlib.sha256(b).hexdigest()
lock=threading.Lock();t=0.
def get(k,target,sha,maxn):
 global t
 if target.exists():
  b=target.read_bytes();assert h(b)==sha;return b
 for j in range(4):
  try:
   with lock:
    time.sleep(max(0.,t-time.monotonic()));t=time.monotonic()+.26
   with urllib.request.urlopen(BASE+urllib.parse.quote(k),timeout=28)as f:b=f.read(maxn+1)
   assert len(b)<=maxn and h(b)==sha
   target.write_bytes(b);return b
  except Exception as e:
   if j==3:print('unavailable',target.name,type(e).__name__,getattr(e,'code',None),flush=True);return None
   if getattr(e,'code',None)==429:
    with lock:t=max(t,time.monotonic()+max(75,int(e.headers.get('Retry-After','75'))))
   time.sleep(2**j)
def grab(item):
 i,(s,z)=item;name=z['path'];d=z['sha256']
 b=get(name,D/f'{i}.json',d,int(z['json_bytes']))
 return dict(idx=i,split=s,path=name,sha256=d,ok=int(b is not None))
v=get('manifest.jsonl',D/'manifest.jsonl','d1392c6e7831c86b6d88b065257be56cfedae3adba8085a1a918ccde029a26fe',30000000)
rows=list(map(json.loads,v.splitlines()));items=[]
for key,n in [('train',512),('test',200)]:
 z=[a for a in rows if a['path'].startswith('trees/webshop/'+key+'/')and a['path'].endswith('.json')]
 print(key,len(z),flush=True);assert len(z)==(5500 if key=='train'else 200)
 z.sort(key=lambda a:h(('crown-011/'+a['path']).encode()))
 items.extend((key,r)for r in z[:n])
with concurrent.futures.ThreadPoolExecutor(max_workers=5)as ex:
 out=[]
 for z in ex.map(grab,enumerate(items)):
  out.append(z)
  if len(out)%50==0:print(len(out),sum(r['ok']for r in out),flush=True)
with (D/'index.csv').open('w')as f:
 w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
print('ok',sum(r['ok']for r in out))
with (R/'crown-download.csv').open('x')as f:
 w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
