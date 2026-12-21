from kelpbox import *
from kelprbpanel import get,norm,canon,column,BytesIO,pq
def domain(t):
 if t.startswith('alpacaeval-')or t in ['mt-bench-easy','mt-bench-med']:return 'chat'
 if t.startswith('llmbar-')or t=='mt-bench-hard':return 'hard'
 if t.startswith('refusals-')or t.startswith('xstest-')or t=='donotanswer':return 'safety'
 assert t=='math-prm'or t.startswith('hep-')
 return 'reason'
def reward():
 files=info('rbpanel');cat={r['name']:r for r in info('catalog')}
 a,h=get(cat[files[0]['file']]);assert h==files[0]['sha']
 A=pq.read_table(BytesIO(a)).to_pydict()
 ids=canon(A);n=len(ids);assert n==2985
 D=np.array(list(map(domain,A['subset'])))
 G=np.array([hashlib.sha256(('kelp-2026|'+' '.join(str(z).lower().split())).encode()).hexdigest()for z in A['prompt']])
 orientation=np.array([1. if int(z,16)%2 else -1. for z in G])
 cols=[];audit=[]
 for r in files:
  if r['state']!='keep':continue
  b,h=get(cat[r['file']]);assert h==r['sha']
  z=norm(json.loads(b));k=canon(z);idx={i:j for j,i in enumerate(k)}
  assert set(k)==set(ids)
  val=column(z,'chosen')-column(z,'rejected')
  x=np.sign(val[[idx[i]for i in ids]])
  cols.append(x*orientation)
  audit.append(dict(model=r['tag'],sha=h,n=n,ties=int((x==0).sum())))
 X=np.stack(cols,1);assert X.shape==(2985,16)
 return X,orientation,G,D,audit
def splitrb(dat,r,sym=False):
 X,y,g,D,_=dat
 test=D==r;train=~test&~np.isin(g,g[test])
 x=X[train];Y=y[train];G=g[train]
 if sym:x=np.vstack([x,-x]);Y=np.r_[Y,-Y];G=np.r_[G,G]
 return (x,Y,G,None),(X[test],y[test],g[test],None)
if __name__=='__main__':
 i,N=map(int,sys.argv[1:3]);D=reward()
 if not i:put('sources0',D[-1])
 rows=[];schedule=[]
 for b in sorted(set(D[-2]))[i::N]:
  for sym in [False,True]:
   data=splitrb(D,b,sym)
   r,l=test_graph('rb',b,data,'sym' if sym else 'mean',detail=True)
   rows.extend(r);schedule.extend(l)
 put('reward'+str(i),rows);put('policy'+str(i),schedule)
