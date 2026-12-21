from jadebase import *
def opsd():
 from datetime import datetime,timedelta
 import io
 p=Path('private/jade/opsd.csv')
 with p.open('rb')as f:
  assert hashlib.file_digest(f,'sha256').hexdigest()==next(csv.DictReader(open('results/shift/jade-fetch0.csv')))['sha']
 periods=[('2015-01','2019-01'),('2019-03','2019-07'),('2020-03','2020-07')]
 cohorts=[[]for _ in periods];last=None
 with p.open(encoding='utf-8-sig')as f:
  rd=csv.reader(f);head=next(rd)
  cols=[head.index(i+'_load_actual_entsoe_transparency')for i in 'DE FR IT ES NL BE'.split()]
  for row in rd:
   m=row[0][:7];t=datetime.fromisoformat(row[0])
   if last is not None:assert t>last
   for j,(lo,hi)in enumerate(periods):
    if lo<=m<hi:
     arr=np.array([float(row[k]or 'nan')for k in cols])
     if not np.isfinite(arr).all():last=None;break
     if not cohorts[j] or last is None or t-last!=timedelta(hours=1):cohorts[j].append([])
     cohorts[j][-1].append(arr);last=t;break
   else:last=None
 seq=[[np.array(x) for x in c if len(x)>4]for c in cohorts]
 thresh=np.median(np.concatenate([x[:-3]for x in seq[0]]),axis=0)
 y=np.concatenate([x[3:]for x in seq[0]]);mu=y.mean(0);sd=y.std(0)
 def make(c):return [((x[:-3]>=thresh).astype(int),(x[3:]-mu)/sd/np.sqrt(6)) for x in c]
 return make(seq[0]),[('load',str(j+2019),make(c))for j,c in enumerate(seq[1:])]
if __name__=='__main__':
 j,n=map(int,sys.argv[1:3]);lib=dll(sys.argv[3])
 if j==0:train,evals=opsd()
 else:
  import jadewear
  train,evals=jadewear.data()
 fn=encode(lib,train);mdl=model(fn(train));result=[]
 for ix,(name,p,seq)in enumerate(evals):
  print(name,p,len(seq),sum(len(w)for w,y in seq),flush=True)
  result.extend(assess(lib,dict(domain=name,unit=p,fit=sum(len(w)for w,y in train)),mdl,fn(seq),147001+100*j+ix))
 putj('trial'+str(j),result)
