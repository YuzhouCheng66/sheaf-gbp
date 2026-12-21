from kelpcatalog import *
from concurrent.futures import ThreadPoolExecutor
def shape(x):
 if isinstance(x,list):return ['list',len(x),shape(x[0]) if x else None]
 if isinstance(x,dict):return {k:(len(v)if isinstance(v,(list,dict))else type(v).__name__) for k,v in list(x.items())[:30]}
 return type(x).__name__
def fetch(i):
 r=rows[i];b,h=get(r);d=json.loads(b)
 if i==0 or 'sample' in r['name']:
  print(i,shape(d))
  if isinstance(d,dict):
   for k in list(d)[:4]:print(k,shape(d[k]))
 return dict(file=r['name'],bytes=len(b),digest=h)
if __name__=='__main__':
 C=list(csv.DictReader(open('results/shift/kelp-catalog0.csv')))
 rows=sorted([r for r in C if r['name'].endswith('/trial1.json')],key=lambda r:r['name'])[:16]+[r for r in C if r['name']=='data/annotations_sample.json']
 with ThreadPoolExecutor(4)as f:put('verdict0',list(f.map(fetch,range(len(rows)))))
