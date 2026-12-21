from kelpdata import *
from collections import Counter
def read(z):
 raw=(root/z.get('repo','spaces/nvidia/judges-verdict')/(z.get('file')or z['name'])).read_bytes()
 assert hashlib.sha256(raw).hexdigest()==z['digest']
 return json.loads(raw)
def info(f):return list(csv.DictReader(open(R/('kelp-'+f+'0.csv'))))
def ident(r):return tuple(r[k]for k in ('user_input','response','reference'))
if __name__=='__main__':
 K=info('verdict')[:16]
 orig=set(ident(r)for r in read(K[0]))
 out=[]
 for i,z in enumerate(K):
  t=read(z);a={ident(r)for r in t}
  out.append(dict(index=i,total=len(t),join=len(orig&a),invalid=sum(not np.isfinite(float(r.get('nv_accuracy')or 0))for r in t)))
 print(out[14])
 for z in info('human'):
  rows=read(z);print(z['name'],len(rows),type(rows))
  if isinstance(rows,list):
   r=rows[0];print(list(r),Counter(v.get('dataset_name')for v in rows).most_common(10))
   ann=r.get('annotations',[None])[0];print('annot',type(ann),list(ann)if isinstance(ann,dict)else 'NA')
   c=Counter(tuple(v.get(k)for k in ('question','gen_answer','gt_answer'))in orig for v in rows);print(c)
   if isinstance(ann,dict):
    for k in ann:
     h=Counter(b[k]for v in rows for b in v['annotations']if type(b[k])in [int,float,str])
     if len(h)<14 and all(isinstance(j,(int,float))for j in h):print(k,h)
 print('done')
 put('align0',out)
