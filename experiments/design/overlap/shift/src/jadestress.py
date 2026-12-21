from jadescore import *
def panel(names):
 from datetime import datetime,timedelta
 import io
 p=Path('private/jade/opsd.csv')
 with p.open('rb')as f:
  assert hashlib.file_digest(f,'sha256').hexdigest()==next(csv.DictReader(open('results/shift/jade-fetch0.csv')))['sha']
 months=['2019-%02d'%i for i in range(7,13)]+['2020-%02d'%i for i in (1,2,7,8,9)]+['2019-01','2019-02']
 periods=[('2015-01','2019-01')]+[(x,x+'x')for x in months]
 spikes={}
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
 for j,c in enumerate(seq[1:]):
  if c:
   arr=np.concatenate(c);z=abs((arr-mu)/sd);k,u=np.unravel_index(z.argmax(),z.shape)
   spikes[months[j]]=dict(country=names.split()[u],peak=arr[k,u],avg=mu[u],sd=sd[u],z=z[k,u],nclip=int((z>8).sum()))
 return spikes,make(seq[0]),[(months[j],make(c))for j,c in enumerate(seq[1:])]
def trial_month(tr,seq,seed):
 x,y=map(np.concatenate,zip(*tr));p=np.bincount(x,minlength=8)/len(x)
 A=tables_seq(tr);Q=D['all'];prior=T.T@p
 full=dec(x,y-y.mean(0))[8:]+y.mean(0)
 b=prepare(Q,A,prior)[0];rng=np.random.default_rng(seed)
 n=0;results={};worst=0.
 for w,y in seq:
  cut=len(w)//2;post=w[cut:];n+=len(post)
  W=T[post].sum(0);lab=y[cut:]
  def add(k,v):results[k]=results.get(k,0)+v
  yy=np.clip(lab,-8/np.sqrt(6),8/np.sqrt(6))
  add('fixed',sq(A[lookup12[post]]-lab[:,None,:]).mean(1).sum())
  add('clipped',sq(A[lookup12[post]]-yy[:,None,:]).mean(1).sum())
  def score(k,F):
   nonlocal worst
   add(k,(sq(A)-sq(F))@W)
   worst=max(worst,abs(T@(F-A)).max())
  u=lookup12[w[:cut,None],rng.integers(0,3,(cut,32))]
  Z=np.array([np.bincount(r,minlength=12)for r in u.T])
  d=np.array([pair(z,Q,prior,b,0)for z in Z]);score('raw',A+d[:,0]);score('cv',A+d[:,1])
  q=np.tile((p*len(x)+1./8)/(len(x)+1),(32,1))
  for _ in range(50):
   q=q*((Z/np.maximum(1.e-20,q@T))@T.T)/cut
   if _+1 in [1,5,50]:
    counts=(q*cut)@T
    F=np.array([predict(z,A,Q,1.)for z in counts])
    score('em'+str(_+1),F)
  num=np.einsum('nw,wu,wd->nud',q,T,full)
  plug=np.where(counts[:,:,None]>1.e-10,cut*num/np.maximum(counts[:,:,None],1.e-15),A)
  # Test directions depend on calibration predictors, no response used.
  B=T@(plug-F).mean(0)
  add('sens2',sq(B[post]).sum());add('span',(2*B[post]*lab).sum())
  s=T[post].T@lab
  def risk(k,D):
   e=(sq(A)-sq(D))@W;t=2*((D-A)*s).sum((1,2))
   add(k,e+t);add(k+'half',e+t*.5);add(k+'zero',e)
   add(k+'slope',2*((T@(D-A).mean(0))[post]*B[post]).sum())
  risk('plug',plug);risk('keep',F)
  for l in [0,1,10,100]:
   H=(counts+1)[:,:,None]*np.eye(12)+l*cut*((T.T*q[:,None,:])@T)
   rhs=cut*num-counts[:,:,None]*A
   alt=A+np.linalg.solve(H,rhs)
   risk('g'+str(l),alt)
 assert worst<1.e-7
 r={k:np.mean(v)/n for k,v in results.items()}
 s=np.sqrt(r['sens2'])
 assert s>1.e-12
 assert abs(2*s*s-r['plugslope']+r['keepslope'])<1.e-9
 r['signed']=(r['plug']-r['keep'])/(2*s)
 for k in ['plug','keep','g0','g1','g10','g100']:
  for t in [.1,.25]:r[k+'stress'+str(int(100*t))]=r[k]-t*r[k+'slope']/s
 return dict(n=n,worst=worst,**r)
if __name__=='__main__':
 from jadedual import gain
 j,n=map(int,sys.argv[1:3]);lib=dll(sys.argv[3])
 names=['DE FR IT ES NL BE','DK NO SE FI EE LV','AT CH CZ PL HU SK','PT SI HR LT RO BG'][j]
 spikes,train,evaluation=panel(names)
 fn=encode(lib,train);tr=fn(train);mdl=model(tr)
 rows=[];dual=[]
 for i,(month,seq) in enumerate(evaluation):
  seed=780193+100*j+i
  if sum(len(w)for w,y in seq)<336:continue
  ev=fn(seq);desc=dict(panel=names,month=month,seed=seed,extra=int(i>=11))
  rows.append(dict(**desc,**spikes[month],**trial_month(tr,ev,seed)))

 putj('stress'+str(j),rows)
