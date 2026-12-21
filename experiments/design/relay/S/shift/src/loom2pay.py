from loom2pipe import *
from scipy.stats import t as student
def summarize(ix,tag):
 def read(key):return list(csv.DictReader((R/f'loom2-{key}{ix}.csv').open()))
 def it(v):return int(v['t'])
 f=read('front');tim=read('times');deadline=read('deadline');p=float(f[0]['wide_share'])
 te,m,l,U=data(tag);v=l[0];a=l[:32];X=te-m;Y=(X@U[:,:32])**2
 w=np.r_[1.,np.full(31,p)]
 def trial(h,k):
  z=a[:k];h=h[:k]
  return np.mean(X*X,1)-(Y[:,:k]@(1-(v/(v+z*h))**2)-np.sum(v*h*(z/(v+z*h))**2))/X.shape[1]
 vals=[]
 for b in range(64,98):
  h=energy(l,v,b,w);vals.append(((1-p)*trial(h,1)+p*trial(h,32)).mean())
 assert abs(vals[0]-float(f[-1]['mse']))<2.e-8
 def margin(d):
  m=d.mean();s=d.std(ddof=1)*student.ppf(.975,5)/np.sqrt(6)
  return m,m-s,m+s
 def vec(arr,key,t):return np.array([float(r[key])for r in sorted(arr,key=lambda x:int(x['rep'])) if it(r)==t])
 rows=[]
 for n in sorted(set(it(r)for r in tim)):
  q=next(b for b,x in enumerate(vals)if x<=float(f[n]['mse'])+1.e-12)
  early=vec(tim,'us',n);late=vec(tim,'us',64);diff,lo,hi=margin(early-late)
  assert len(early)==6
  rr=dict(kind=tag,t=n,match=q+64,latency=early.mean(),wait=diff,waitlo=lo,waithi=hi,breakeven=max(diff,0)/q if q else 0,
    fraction=float(f[n]['retained']))
  for us in [.05,.1,.25,.5,1.,2.,4.,8.]:
   rr['fraction_'+str(us)]=np.mean(early-late<=q*us)
  rows.append(rr)
 detail=[]
 for limit in [75,100,125,150,200]:
  c=[r for r in deadline if int(r['deadline'])==limit]
  for n in sorted(set(it(r)for r in c)):
   d=vec(c,'risk',64)-vec(c,'risk',n)
   av,lo,hi=margin(d)
   detail.append(dict(kind=tag,t=n,deadline=limit,diff=av,lo=lo,hi=hi,win=int(np.sum(d>0)),mean=vec(c,'risk',n).mean(),miss=vec(c,'late',n).mean(),us=vec(c,'us',n).mean()))
 # input-dependent extra conditional refit on paired auxiliary mask
 tr=loadimg(tag,'train');s=length(bitmap(tr));cap=128+int(np.median(s))
 flag=length(bitmap(te))<=cap-128
 A=cameras(l,v,U,p)
 out=[]
 for cond in [False,True]:
  losses=[]
  for label in ['static','preview']:
   pred=np.zeros(len(te))
   for k in (1,32):
    F,enc=A[key(label,k)]
    W,Q,center=conditional(tr[(s<=cap-128)==(k==32)],m,F,v,k)if cond else(enc[:k].T,U[:,:k],m)
    take=flag==(k==32)
    pred[take]=expected(te,take,F,W,Q,center,v)/X.shape[1]
   losses.append(pred)
  d=losses[0]-losses[1];avg=d.mean();rad=d.std(ddof=1)*student.ppf(1-.05/16,len(d)-1)/np.sqrt(len(te))
  out.append(dict(kind=tag,retrained=int(cond),late=losses[0].mean(),early=losses[1].mean(),gap=avg,lo=avg-rad,hi=avg+rad))
 return rows,detail,out
if __name__=='__main__':
 i=int(sys.argv[1]);vals=summarize(i,['mnist','fashion','kmnist','cifar'][i])
 for tag,rr in zip(['pay','timeout','condition'],vals):save(tag+str(i),rr)
