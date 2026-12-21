"""Paired delete-one-block stability for ratios with method-independent zero predictor."""
from branchbase import put,res,sys,np,csv
from collections import defaultdict
def read(n):
 return list(csv.DictReader(open(res/('branch-'+n+'.csv'))))
rows=[]
for i,data in enumerate(['HAR','04','08','prompt','tau']):
 samples=read('units'+str(i))if i<3 else [r for j in range(6)for r in read('analytic'+str(j))if r['kind']==data and r['mode']=='0'and r['topo']=='equal']
 units=sorted(set(a['unit']for a in samples));w=np.zeros(len(units))
 # On recordings compute each unit's own prior baseline without reconstructing raw windows.
 # Recover from 'all' is invalid. Use raw windows below.
 b=np.zeros(len(units));Y=np.zeros((len(units),4,4))
 for h,r in enumerate(samples):
  j=units.index(r['unit']);w[j]=float(r['n']) if i<3 else 1
  if i>=3:b[j]=float(r['base'])
  if r['name'] in ('full','robust','axes','informed'):
   Y[j,['full','robust','axes','informed'].index(r['name']),int(r['k'])-1]=float(r['mse'])
 if i<3:
  from branchwindows import read as get,params
  t,v,g=get(i)
  mu,sd,W,Q,l,mn=params(t);p=((v-mu)/sd).mean(1)@W@Q
  for j,q in enumerate(units):b[j]=np.mean(p[g==int(q)]**2)
 for j,q in enumerate(units+['all']):
  a=w.copy()
  if j<len(w):a[j]=0
  gains=np.average(b[:,None,None]-Y,weights=a,axis=0)
  assert min(gains[-1])>0
  scores=(gains/gains[-1]).min(1)
  rows.append(dict(data=data,omit=q,full=scores[0],robust=scores[1],axes=scores[2],delta=scores[1]-scores[0]))
put('leave0',rows)
