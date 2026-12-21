from loom2core import *
from collections import defaultdict
from scipy.stats import t
def group(src,n=12):
 for i in range(n):
  with open(R/('loom2-'+src+str(i)+'.csv'),newline='') as h:yield from csv.DictReader(h)
def interval(x):
 x=np.asarray(x);a=x.mean();rad=x.std(ddof=1)*t.ppf(.995,len(x)-1)/np.sqrt(len(x))
 return a,a-rad,a+rad
def run():
 for src,keys,fields in [('menu','kind k plan rule','mse mc clip used active search_ms xfit_ms final_ms us size score q menu'),('modes','kind plan mode','align energy pred real test_align test_energy alpha train')]:
  z=defaultdict(list);out=[]
  for r in group(src):z[tuple(r[k]for k in keys.split())].append(r)
  for key,rr in sorted(z.items()):
   o=dict(zip(keys.split(),key));o['n']=len(rr)
   for f in fields.split():
    x=[float(r[f])for r in rr]
    o[f]=np.median(x) if f in ['us','xfit_ms','final_ms','search_ms','menu']else np.average(x,weights=[float(r['rows']) if key[0]=='tau'else 1 for r in rr])
   out.append(o)
  save('stat'+src,out)
 z=defaultdict(list);pairs=defaultdict(list)
 for r in group('compare'):
  fields=list(r)[5:];z[r['kind'],int(r['k']),r['unit'],r['row']].append([float(r[f])for f in fields])
 for (kind,k,u,j),v in z.items():
  assert len(v)==(70 if kind=='tau'else 1)
  pairs[kind,k].append(np.mean(v,axis=0))
 out=[]
 for (kind,k),a in sorted(pairs.items()):
  for f,x in zip(fields,np.stack(a).T):
   avg,lo,hi=interval(x)
   out.append(dict(kind=kind,k=k,field=f,n=len(x),avg=avg,low=lo,high=hi,positive=int(np.sum(x>1e-11))))
 save('statcompare',out)
if __name__=='__main__':run()
