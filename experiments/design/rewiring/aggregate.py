"""Aggregate a fresh full replay from its scratch directory. Requires Python 3.11+."""
from pathlib import Path
import statistics as st,collections as co,hashlib,csv,math
assert __debug__
root=Path(__file__).resolve().parent
data=root/'results/shift'
def rows(name):
 return [r for p in sorted(data.glob('larch-'+name+'.csv'))for r in csv.DictReader(p.open())]
def near(a,b,tol=1e-8):
 assert abs(float(a)-float(b))<=tol,(a,b)
def val(r,k):return float(r[k])
def av(a,k):return st.mean(val(r,k)for r in a)
from itertools import groupby
import io
if not data.exists():data=root.parent/'results/shift'
def collect(tag):
 groups=co.defaultdict(list);keys=set();cnt=0
 for p in sorted(data.glob('larch-'+tag+'?.csv')):
  for r in csv.DictReader(p.open()):
   cnt+=1
   st0=r['stream'];m=r['method'];task=r['task'];src=r['source'] if tag!='extra' else 'wild20'
   j=r['j']if 'j'in r else r['k']if 'k'in r else (src,task,r['seed'],r['law'])
   key=(j,st0,r['draw'],m)
   assert key not in keys;keys.add(key)
   N=int(r['N']);H=int(r['H']);assert H==min(N//4,1024)
   base=val(r,'base');gain=val(r,'gain');risk=val(r,'risk');near(base-risk,gain,1e-10)
   assert 0<=risk<.251 and -.00000001<=val(r,'allopt')<=val(r,'face')+1e-9<=base+2e-9
   if 'error'in r:assert val(r,'error')<1e-10
   if m=='bound':near(r['rate'],min(.5,math.sqrt((1/val(r,'start')-1)/(N-H))))
   if 'off'in r and m in ['bound','plug','center','fast','inside']:near(r['off'],0)
   assert st0 in ('shuffle','iid','fixed')
   mus=[float(r.get(k,0))for k in ['drift','tokens','sd','sec','prep','mc','off','total']]
   if m in ('frozen','half')or st0=='fixed':mus[0]=0.
   if m in ('inside','legacy','one','unmasked'):mus[4]=0.
   groups[src,st0,m,task].append((gain,risk,base,val(r,'uniform'),val(r,'face'),val(r,'allopt'),N,*mus,j))
 assert cnt==dict(line=36288,test=24320,rate=100480,extra=35840)[tag],(cnt,tag)
 return groups
def directions():
 # Yield group and task contrasts, retaining exact tape alignment across policies.
 matched={}
 for tag in ['direction','cap','path','rare']:
  A=rows(tag+'?')
  assert len(A)==dict(direction=8736,cap=6912,path=41472,rare=225)[tag]
  if tag=='rare':
   for r in A:
    yield dict(run=tag,source='four',stream='iid',method=r['method'],task=r['j']+'_'+r['law'],tasks=1,tapes=r['reps'],N=r['T'],gain=-float(r['excess']),start=r['w'],d=r['d'],regret=r['regret'])
   continue
  sets=co.defaultdict(dict);seen=set()
  for r in A:
   j=int(r['j']);k=int(r['draw']);m=r['method'];name=m if tag!='path'else m+'_'+r['rule']
   assert (j,k,name) not in seen;seen.add((j,k,name))
   if tag!='path':
    assert val(r,'bal')<1e-10 and val(r,'err')<1e-10
    near(val(r,'align')*(val(r,'N')-val(r,'H'))/(4*val(r,'N')),r['direct'])
   if tag=='cap':matched[j,k,m]=(val(r,'gain'),val(r,'direct'))
   if tag=='path'and r['rule']=='bound'and m in ('assignment','cap3'):assert matched[j,k,m]==(val(r,'gain'),val(r,'direct'))
   if m.startswith('cap'):assert val(r,'weight')>=1/int(m[-1])-1.e-8
   src=r['source']if tag=='direction'else 'models27'
   sets[src,name][r['task'],j,k]=r
  if tag=='cap':
   one=sets['models27','assignment'];three=sets['models27','cap3']
   sets['models27','cap3_minus_assignment']={k:dict(v,gain=val(v,'gain')-val(one[k],'gain'),base=val(v,'base')-val(one[k],'gain'),direct=val(v,'direct')-val(one[k],'direct'))for k,v in three.items()}
  for (src,m),D in sorted(sets.items()):
   tasks=sorted(set(k[0]for k in D))
   assert len(tasks)==(27 if tag!='direction'else 7 if src=='wild'else 6)
   for task in ['ALL']+tasks:
    z=[r for (t,j,k),r in D.items()if task=='ALL'or task==t];g=sorted(val(r,'gain')for r in z)
    by=co.defaultdict(list);panel=co.defaultdict(list)
    for r in z:by[r['task']].append(val(r,'gain'));panel[r['j']].append(val(r,'gain'))
    assert all(len(x)==(24 if tag=='direction'else 64)for x in panel.values())
    u=list(map(st.mean,by.values()));n=len(u)
    se=math.sqrt(sum(st.variance(x)/len(x)for x in panel.values()))/len(panel)
    ci=({6:2.570582,7:2.446912,27:2.055529}[n]*st.stdev(u)/math.sqrt(n))if n>1 else 0
    b=av(z,'base');x=st.mean(g)
    yield dict(run=tag,source=src,stream='shuffle',method=m,task=task,tasks=n,tapes=len(z),N=av(z,'N'),MSE=b-x,D=b,gain=x,MCSE=se,lower=x-ci if n>1 else '',upper=x+ci if n>1 else '',wins=sum(t>0 for t in u),loss=sum(t<0 for t in g)/len(g),q10=g[len(g)//10],direct=av(z,'direct'),start=av(z,'weight')if 'minus'not in m else '',ms=av(z,'prep')*1000 if tag!='path'and 'minus'not in m else '')
def transfer():
 a=rows('safe?')+rows('away?');b=rows('budget?')
 assert len(a)==13824 and len(b)==5184
 seen=set();G=co.defaultdict(list);main={}
 for r in a:
  t=r['task'];s=r['source'];h=r['study'];i=int(r['draw']);key=(s,t,h,i)
  assert key not in seen and ((s==t)==(h!='away'));seen.add(key)
  if h=='main':main[t,i]=r
  M=val(r,'N')-val(r,'H');w=val(r,'weight');c=min(.5,math.sqrt((1/w-1)/M))
  near(((1/w-1)/c+c*M/(1-c))/(4*val(r,'N')),r['bound'])
  near(max(0,val(r,'pop')-val(r,'bound')),r['cert'])
  for tag in [t,'ALL']:G[h,tag].append(r)
 assert len(G)==4*28
 def aggregate(tag,t,m,x,g,law='shuffle'):
  y=sorted(g);v=av(x,'base');mean=st.mean(y)
  return dict(run=tag,source='models27',method=m,stream=law,task=t,tapes=len(x),N=av(x,'N'),gain=mean,D=v,MSE=v-mean,q10=y[len(y)//10],loss=sum(w<0 for w in y)/len(y),mean_cumulative_gain=st.mean(val(r,'N')*w for r,w in zip(x,g)),bound=av(x,'bound')if m=='alg'and 'bound'in x[0]else '',cert_positive=sum(val(r,'cert')>0 for r in x)if m=='alg'and 'cert'in x[0]else '')
 for (h,t),x in sorted(G.items()):
  assert len(x)==(27 if t=='ALL'else 1)*(416 if h=='away'else 32)
  for m in ['pure','alg','ucb','cons5','cons20','gate']+(['score']if h=='main'else[]):
   yield aggregate(h,t,m,x,[val(r,m)for r in x])
  if h=='away'and t!='ALL':
   for s in sorted({r['source']for r in x}):
    z=[r for r in x if r['source']==s];assert len(z)==16
    for m in ['pure','alg','ucb','cons5','cons20','gate']:
     yield aggregate('pair',s+'->'+t,m,z,[val(r,m)for r in z])
 L=co.defaultdict(list)
 for r in b:
  t=r['task'];i=int(r['draw'])
  if r['stream']=='shuffle':
   for k in ['pure','alg']:near(r[k],main[t,i][k],1.e-11)
  for s in ['ALL',t]:L[r['stream'],r['B'],s].append(r)
 assert len(L)==2*3*28
 for (law,cap,t),z in sorted(L.items()):
  assert len(z)==(864 if t=='ALL'else 32)
  for m in ['pure','alg','gain']:
   item=aggregate('budget'+cap,t,m,z,[val(r,m)for r in z],law)
   if m=='gain':
    item['budget_fraction_median']=st.median(float(cap)/((val(r,'N')-val(r,'H'))*val(r,'base')) for r in z)
    # Each positive directed assignment entry has symmetrized mass >=1/12, D_e=1/48, so a<=1/4.
    item['rate_range_tasks']=len({r['task'] for r in z if float(cap)<=min(math.sqrt(val(r,'N')-val(r,'H')),(val(r,'N')-val(r,'H'))/64) })
   yield item
def rerun():
 z=rows('iid?');assert len(z)==22464
 A=co.defaultdict(list);old={(r['task'],r['source'],r['draw']):val(r,'pure')for r in rows('away?')}
 for r in z:
  key=r['task'],r['source'],r['draw'];near(old[key],r['pure'])
  if r['stream']=='iid':assert val(r,'drift')>=-1e-12
  assert int(r['reps'])==16 and val(r,'moment')+1e-15>=val(r,'gain')**2
  for k in ('ALL',r['source']+'->'+r['task']):A[r['stream'],k].append(r)
 assert len(A)==1406
 for (law,t),x in sorted(A.items()):
  assert len(x)==(11232 if t=='ALL'else 16)
  yield dict(run='recheck',source='models27',method='alg',stream=law,task=t,tapes=len(x)*16,N=av(x,'N'),gain=av(x,'gain'),drift=av(x,'drift'),loss=av(x,'loss'),direct=av(x,'pure'))
def summary():
 ans=[]
 for tag in ['line','test','rate','extra']:
  G=collect(tag)
  for src,law,m in sorted({k[:3] for k in G}):
   blocks={t:G[src,law,m,t]for s,l,mm,t in G if (s,l,mm)==(src,law,m)}
   assert len(blocks)==dict(original=6,added=6,tab=6,wild=7,wild20=20)[src]
   for t,z in blocks.items():
    assert len(z)==dict(original=192,added=96,tab=256,wild=128,wild20=128)[src]
   def agg(task,B):
    n=len(B);L=sum(B.values(),[]);a=list(zip(*L));x=[sum(c)/len(c) for c in a[:-1]]
    g=[sum(u[0]for u in z)/len(z) for z in B.values()]
    pools=co.defaultdict(list)
    for z in B.values():
     for item in z:pools[item[-1]].append(item[0])
    se=math.sqrt(sum(st.variance(z)/len(z)for z in pools.values()))/len(pools)
    ci=({6:2.570582,7:2.446912,20:2.093024}[n]*st.stdev(g)/math.sqrt(n))if n>1 else 0
    q=sorted(a[0]);loss=sum(v<0 for v in q)/len(q)
    res=dict(run=tag,source=src,stream=law,method=m,task=task,tasks=n,tapes=len(L),N=x[6],total=x[14]or '',MSE=x[1],D=x[2],uniform=x[3],face=x[4],allopt=x[5],gain=x[0],MCSE=se,lower=x[0]-ci if n>1 else '',upper=x[0]+ci if n>1 else '',wins=sum(v>0 for v in g),loss=loss,q10=q[len(q)//10],drift=x[7]if tag in ('line','test')and m not in ('frozen','half')and law!='fixed'else '',tokens=x[8]if x[8]>0 else '',sd=x[9]or '',ms=1000*(x[10]+x[11])if x[10]>=0 else '',mc=x[12]or '',off=x[13]if tag=='rate'else '')
    return {k:format(v,'.11g')if isinstance(v,float)else v for k,v in res.items()}
   ans.append(agg('ALL',blocks))
   for t in sorted(blocks):ans.append(agg(t,{t:blocks[t]}))
  del G
 ans.extend(directions());ans.extend(transfer());ans.extend(rerun())
 f=io.StringIO();w=csv.DictWriter(f,fieldnames=list(ans[0])+['direct','start','d','regret','mean_cumulative_gain','bound','cert_positive','budget_fraction_median','rate_range_tasks'],lineterminator='\n')
 w.writeheader();w.writerows(ans)
 return f.getvalue()
def save():(root/'summary.csv').write_text(summary())

if __name__ == '__main__':
 import sys
 if not __debug__ or len(sys.argv)!=2:
  raise SystemExit("Usage: python3 -B aggregate.py FULL_REPLAY_DIRECTORY")
 root=Path(sys.argv[1]).resolve()
 data=root/'results/shift'
 if not data.is_dir() or root==Path(__file__).resolve().parent:
  raise SystemExit("Supply a separate full replay directory containing results/shift")
 sys.stdout.write(summary())
