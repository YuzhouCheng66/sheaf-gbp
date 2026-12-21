"""Only take public numeric score/cost fields. No archived tools or text are executed."""
import csv,hashlib,json,time,urllib.request,collections,concurrent.futures,sys,os,gzip
from pathlib import Path
P=Path('private/prism');P.mkdir(exist_ok=True)
R=Path('results/shift')
with open('shift/prism-tau.csv')as f:manifest=list(csv.DictReader(f))
common=list(dict.fromkeys(z['model'] for z in manifest if z['domain']!='banking_knowledge'))
assert len(common)==8
def run(pair):
 i,z=pair;url=z['url'];assert url.startswith('https://sierra-tau-bench-public.s3.us-west-2.amazonaws.com/submissions/')
 p=P/f'tau-{i}.csv'
 if p.exists():return json.loads((P/f'meta-{i}.json').read_text())
 for it in range(4):
  try:
   with urllib.request.urlopen(url,timeout=100)as f:
    data=f.read(360000001);etag=f.headers.get('ETag','').strip('"')
   assert len(data)<360000001
   h=hashlib.sha256(data).hexdigest()
   obj=json.loads(data);size=len(data);del data
   sims=obj['simulations'];assert isinstance(sims,list)and len(sims)>0
   rows=[];costs=binary=nonempty=0;seed=set()
   for s in sims:
    a=s.get('reward_info')or {};v=a.get('reward')
    c=s.get('agent_cost');u=s.get('user_cost')
    seed.add(s.get('seed'));costs+=int(c!=None and u!=None)
    nonempty+=int(v!=None);binary+=int(v in [0,1])
    rows.append([s['task_id'],s['trial'],s.get('seed'),v,c,u])
   tasks=collections.Counter(str(x[0]) for x in rows)
   info=dict(idx=i,model=z['model'],domain=z['domain'],size=size,sha=h,etag=etag,n=len(tasks),trials=len(sims),unique=len(set((str(x[0]),x[1])for x in rows)),complete=sum(x==4 for x in tasks.values()),usable=nonempty,is_binary=binary==nonempty,costs=costs,seeds=len(seed))
   with p.with_suffix('.tmp').open('w')as f:
    w=csv.writer(f);w.writerow('task trial seed reward agent user'.split());w.writerows(rows)
   info['panelhash']=hashlib.sha256(p.with_suffix('.tmp').read_bytes()).hexdigest()
   (P/f'meta-{i}.json').write_text(json.dumps(info));p.with_suffix('.tmp').rename(p)
   print(i,z['domain'],size,len(tasks),costs,flush=True);return info
  except Exception as exc:
   print(i,type(exc).__name__,str(exc)[:85],flush=True)
   time.sleep([1,3,7,1][it])
 return None
entries=[(32,manifest[32])]
assert 'gpt-5-4_' in entries[0][1]['model']
out=[run(entries[0])]
assert all(out)
with (R/'prism-extra.csv').open('x')as f:
 w=csv.DictWriter(f,list(out[0]));w.writeheader();w.writerows(out)
for name in ('airline','retail','telecom'):
 url='https://raw.githubusercontent.com/sierra-research/tau2-bench/9daa383b5fe51615248e320759c86a9e100ba5fa/data/tau2/domains/'+name+'/split_tasks.json'
 for it in range(4):
  try:
   buf=urllib.request.urlopen(url,timeout=45).read();x=json.loads(buf)
   assert set(x['train'])|set(x['test'])==set(x['base'])
   (R/('prism-'+name+'.json')).write_bytes(buf);break
  except Exception:
   if it==3:raise
   time.sleep(2)
