from fernsweep import file
from fernscore import *
from pathlib import Path
import csv,hashlib,sys
P=Path("private/iris")
P.mkdir(exist_ok=True,parents=True)
O=Path("results/shift")
def put(tag,rows):
 with (O/('iris-'+tag+'.csv')).open('x')as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def restore(k):
 with (O/('iris-cache%d.csv'%(k%10))).open()as f:r=next(x for x in csv.DictReader(f)if int(x['k'])==k)
 p=P/('task%d.npy'%k)
 assert digest(p)==r['digest']
 return {t:r[t]for t in ['source','task','law','seed']},np.load(p)
def build(k):
 name,x,source=file(k)
 p=P/('task%d.npy'%k)
 with p.open("xb")as f:np.save(f,x)
 assert x.shape==(9216,12) and x.min()>=0 and x.max()<=1
 print('ok',k,flush=True)
 return dict(k=k,source=source,**name,digest=digest(p))
if __name__=='__main__':
 i,n=map(int,sys.argv[1:])
 put('cache'+str(i),[build(j) for j in range(i,72,n)])
