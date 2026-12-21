import csv,sys
from pathlib import Path
i,n=map(int,sys.argv[1:])
p=Path('results/shift/atrium-cert'+str(i)+'.csv')
a=list(csv.DictReader(p.open()))
for t in sorted({r['t']for r in a},key=float):
 b=[x for x in a if x['t']==t]
 assert len(b)==47
 def val(x,k):return tuple(int(x[k+str(j)])for j in range(1,5))
 u=val(b[0],'u')
 assert all(val(x,'u')==u for x in b)
 gains=[val(x,'g')for x in b]
 kept=[q for q in sorted(set(gains))if not any(q!=r and all(x<=y for x,y in zip(q,r))for r in gains)]
 print(t,*u,len(kept))
 for r in kept:print(*r)
