from loom2core import *
from collections import defaultdict
from scipy.stats import t
def group(src,n=8):
 for i in range(n):
  with open(R/('loom2-'+src+str(i)+'.csv'),newline='') as h:yield from csv.DictReader(h)
def ci(x):
 x=np.asarray(x)
 a=x.mean();rad=x.std(ddof=1)*t.ppf(.995,len(x)-1)/np.sqrt(len(x))
 return a,a-rad,a+rad
z=defaultdict(list);out=[]
fields=['d1','df','interaction','forecast1','forecastf','simple','switch1','clip1','clipf','decision']
for r in group('diff'):
 k=r['kind'];uid=(r['unit'],r['row']if k=='tau' else '')
 z[k,r['method'],uid].append([float(r[f])if r[f] else np.nan for f in fields])
units=[];gg=defaultdict(list)
for (k,m,u),a in sorted(z.items()):
 if k=='tau':assert len(a)==70
 x=np.mean(a,axis=0)
 rec=dict(kind=k,method=m,unit=u[0],row=u[1],n=len(a),**dict(zip(fields,x)))
 units.append({l:(''if str(v)=='nan'else v)for l,v in rec.items()})
 gg[k,m].append(x)
save('units',units)
for (k,m),a in sorted(gg.items()):
 M=np.stack(a);assert len(M)==dict(prompt=57,tau=70).get(k,32)
 for j,f in enumerate(fields+['clipinter','traininter']):
  x=M[:,j]if j<len(fields)else M[:,8]-M[:,7]if f=='clipinter'else M[:,4]-M[:,3]
  if np.isnan(x).all():continue
  assert np.isfinite(x).all()
  avg,lo,hi=ci(x)
  out.append(dict(kind=k,method=m,field=f,n=len(x),avg=avg,lo=lo,hi=hi,positive=(x>0).sum(),switch=((M[:,0]<0)&(M[:,1]>0)).sum()))
  if m=='fixed'and f in ['d1','df','interaction','clipinter','traininter']:print(k,f,*np.round([avg,lo,hi],7),int((x>0).sum()))
save('interval',out)
z=defaultdict(list)
for r in group('grid'):z[r['kind'],int(r['k']),r['method']].append(r)
out=[]
for (kind,k,m),rr in sorted(z.items()):
 o=dict(kind=kind,k=k,method=m,n=len(rr))
 for f in 'mse mc clip us bytes fit_ms design_ms v mean channels active q'.split():
  if not rr[0].get(f):continue
  x=[float(r[f])for r in rr]
  o[f]=np.median(x) if f in ['us','fit_ms','design_ms']else np.average(x,weights=[float(r['rows']) if kind=='tau'else 1 for r in rr])
 out.append(o)
save('summary',out)
