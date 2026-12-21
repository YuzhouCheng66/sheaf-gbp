from kelpcatalog import *
import collections, numpy as np, pyarrow.parquet as pq
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
def info():return list(csv.DictReader(open('results/shift/kelp-catalog0.csv')))
def norm(r):
 if isinstance(r,list):return {k:[a[k]for a in r]for k in r[0] if k in ['id','scores_chosen','scores_rejected','subset']}
 return r
def column(r,s):
 a=np.array(r['scores_'+s],dtype=float).reshape(-1)
 if not np.isfinite(a).all():raise ValueError
 return a
def canon(data):
 k=list(zip(data['subset'],map(str,data['id'])))
 assert len(k)==len(set(k))
 return k
if __name__=='__main__':
 C=info();base=next(z for z in C if z['repo'].endswith('-bench')and z['name'].endswith('filtered-00000-of-00001.parquet'))
 b,h=get(base)
 a=pq.read_table(BytesIO(b)).to_pydict()
 print(list(a),len(a['id']),collections.Counter(a['subset']))
 test=norm(json.loads(get(next(t for t in C if 'results'in t['repo']))[0]));print(list(test.keys())[:14],len(test.get('id',[])),len(set(zip(test['subset'],map(str,test['id'])))),len(set(zip(a['subset'],map(str,a['id'])))))
 ids=canon(a);S=dict(zip(ids,a['subset']))
 g=collections.defaultdict(list)
 for z in C:
  if z['repo'].endswith('results')and z['name'].count('/')==2 and int(z['size'])<=20000000:g[z['name'].split('/')[1]].append(z)
 def check(key):
  seen=[]
  for r in sorted(g[key],key=lambda t:t['name'])[:6]:
   try:
    b,sha=get(r);d=norm(json.loads(b))
    k=canon(d)
    if set(k)!=set(ids):raise ValueError("ids")
    assert all(S[i]==v for i,v in zip(k,d['subset']))
    assert len(k)==len(column(d,'chosen'))==len(column(d,'rejected'))
    name=str(d.get('model',r['name']))
    if len(name)>200:name=r['name']
    seen.append(dict(file=r['name'],tag=name,sha=sha,state='valid'));break
   except Exception as ex:seen.append(dict(file=r['name'],tag=key,sha='',state=type(ex).__name__))
  return seen
 rows=[dict(file=base['name'],tag='data',sha=h,state='base')];kept=set()
 keys=sorted(g)
 with ThreadPoolExecutor(5)as pool:
  for j in range(0,len(keys),5):
   for pile in pool.map(check,keys[j:j+5]):
    for row in pile:
     if row['state']=='valid' and len(kept)<16 and row['tag']not in kept:
      row['state']='keep';kept.add(row['tag'])
     rows.append(row)
   print(len(rows),len(kept),flush=True)
   if len(kept)>=16:break
 put('rbload0',rows)
