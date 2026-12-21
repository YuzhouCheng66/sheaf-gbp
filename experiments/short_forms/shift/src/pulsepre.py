"""Coverage only. No model fits, outcomes by item, or held-out labels."""
from pathlib import Path
import pyreadstat,numpy as np
from collections import Counter
import csv,re
P=Path('private/pulse');R=Path('results/shift')
_,m=pyreadstat.read_sav(str(P/'st.sav'),metadataonly=True)
cols=[k for k in m.column_names if k.startswith('STA_')]
assert len(cols)==120
x,_=pyreadstat.read_sav(str(P/'st.sav'),usecols=cols+['SiteID','CohortID','SchID','FullID'])
valid=x[cols].isin(range(1,6)).all(axis=1)
print('valid SSES',len(x),int(valid.sum()),x.FullID.nunique(),flush=True)
A=[]
for t,v in x[valid].groupby(['SiteID','CohortID']):
 h=v.groupby('SchID').size().to_numpy()
 A.append(['school',str(t[0])+'-'+str(t[1]),len(v),len(h),int(np.minimum(16,h).sum())])
F=['Finnish','Turkish','German','Russian','Hungarian','Spanish','French','Polish','Portuguese','Italian','Dutch','Swedish','Czech','Danish','Norwegian','Chinese']
sizes={k:Counter() for k in ['native','type','repeat','sc','complete']};n=0;ids=set()
with (P/'eng.csv').open(encoding='latin1')as f:
 r=csv.reader(f);h=next(r)
 items=[h.index('q%d_%d'%(k,j))for k in [19,20,21,22,24,25,26,27,29,30]for j in range(1,5)]
 for row in r:
  n+=1;ids.add(row[1])
  for k,i in [('native',6),('type',28),('repeat',16),('sc',25)]:sizes[k][row[i]]+=1
  if all(row[j]in ('0','1')for j in items):sizes['complete'][row[6]]+=1
print('english',n,len(ids),flush=True)
for k,v in sizes.items():
 for l,t in v.most_common(40):
  if t>=500 and len(l)<45 and re.fullmatch('[a-zA-Z0-9 ,_.;-]*',l):A.append([k,l,t,'',''])
with (R/'pulse-pre.csv').open('x')as z:
 w=csv.writer(z);w.writerow('variable code n schools capped'.split());w.writerows(A)
