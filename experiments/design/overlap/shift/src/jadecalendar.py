from jadescore import *
def panel(names):
 from datetime import datetime,timedelta
 import io
 p=Path('private/jade/opsd.csv')
 with p.open('rb')as f:
  assert hashlib.file_digest(f,'sha256').hexdigest()==next(csv.DictReader(open('results/shift/jade-fetch0.csv')))['sha']
 months=['2019-%02d'%i for i in range(7,13)]+['2020-%02d'%i for i in (1,2,7,8,9)]
 periods=[('2015-01','2019-01')]+[(x,x+'x')for x in months]
 cohorts=[[]for _ in periods];last=None
 with p.open(encoding='utf-8-sig')as f:
  rd=csv.reader(f);head=next(rd)
  cols=[head.index(i+'_load_actual_entsoe_transparency')for i in names.split()]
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
 return make(seq[0]),[(months[j],make(c))for j,c in enumerate(seq[1:])]
def measure_month(names,m,tr,seq,seed):
 x=np.concatenate([w for w,y in tr])
 p=np.bincount(x,minlength=8).astype(float)/len(x)
 a=tables_seq(tr);Q=D['all'];prior=T.T@p
 b=prepare(Q,a,prior)[0]
 rng=np.random.default_rng(seed)
 metrics=np.zeros((32,7));times=np.zeros(4)
 n=0;err=0.
 for w,y in seq:
  cut=len(w)//2
  post=w[cut:];n+=len(post)
  metrics[:,0]+=sq(a[lookup12[post]]-y[cut:,None,:]).mean(1).sum()
  u=lookup12[w[:cut,None],rng.integers(0,3,(cut,32))]
  Z=np.array([np.bincount(r,minlength=12)for r in u.T])
  for idx,l in enumerate([0.,1000.]):
   t=time.perf_counter()
   dx=np.array([pair(z,Q,prior,b,l)for z in Z])
   times[idx]+=time.perf_counter()-t
   t=time.perf_counter()
   q=np.tile((p*len(x)+1./8)/(len(x)+1),(32,1))
   for _ in range(50):
    q=(q*((Z/np.maximum(1.e-20,q@T))@T.T)+l*p)/(cut+l)
   assert abs(q.sum(1)-1).max()<1.e-8
   em=np.array([predict(z,a,Q,1.)-a for z in ((cut+l)*q)@T])
   times[2+idx]+=time.perf_counter()-t
   for k,d in enumerate([dx[:,0],dx[:,1],em]):
    v=(sq(d)+2*(a*d).sum(-1))@T[post].sum(0)
    metrics[:,1+idx*3+k]-=v
    if idx==0 and k==1:
     for i in [0,31]:
      delta=sq((a+d[i])[lookup12[post]]-y[cut:,None,:])-sq(a[lookup12[post]]-y[cut:,None,:])
      err=max(err,abs(delta.mean(1).sum()-v[i]))
 assert err<1.e-7
 metrics/=n
 r=dict(panel=names,month=m,seed=seed,train=len(x),total=sum(len(w)for w,y in seq),n=n,nseg=len(seq),err=err)
 for k,v in zip('fixed raw cv em priorraw priorcv priorem'.split(),metrics.T):
  r[k]=v.mean();r[k+'_se']=v.std(ddof=1)/np.sqrt(32)
 r['diff']=r['cv']-r['raw']
 r['se']=(metrics[:,2]-metrics[:,1]).std(ddof=1)/np.sqrt(32)
 for k,t in zip(['both_us','priorboth_us','em_us','priorem_us'],times):r[k]=t*1.e6/(len(seq)*32)
 return r
if __name__=='__main__':
 j,n=map(int,sys.argv[1:3]);lib=dll(sys.argv[3])
 names=['DE FR IT ES NL BE','DK NO SE FI EE LV','AT CH CZ PL HU SK','PT SI HR LT RO BG'][j]
 train,evaluation=panel(names)
 fn=encode(lib,train);tr=fn(train);mdl=model(tr)
 rows=[];nested_out=[];manifest=[]
 for i,(month,seq) in enumerate(evaluation):
  seed=780193+100*j+i
  size=sum(len(w)for w,y in seq)
  manifest.append(dict(panel=names,month=month,n=size,eligible=int(size>=336)))
  if size<336:continue
  ev=fn(seq)
  rows.append(measure_month(names,month,tr,ev,seed))
  nested_out.extend(assess(lib,dict(panel=names,month=month,seed=seed),mdl,ev,seed))
 for tag,out in [('calendar',rows),('monthly',nested_out),('elig',manifest)]:putj(tag+str(j),out)
