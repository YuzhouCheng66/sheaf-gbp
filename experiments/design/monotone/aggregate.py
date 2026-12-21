"""Aggregate a fresh full replay from its scratch directory. Requires Python 3.11+."""
import csv,math,io,statistics as st,collections as co,hashlib
from pathlib import Path
assert __debug__
root=Path(__file__).resolve().parent
data=root/'results/shift'
if not data.exists():data=root.parent/'results/shift'
def read(name):
 for f in sorted(data.glob('birch-'+name+'.csv')):
  with f.open()as h:yield from csv.DictReader(h)
def near(x,y,tol=1.e-9):assert abs(float(x)-float(y))<=tol,(x,y)
def mean(c):
 c=list(c);return math.fsum(c)/len(c)
def avg(z,k):return mean(float(r[k])for r in z)
def mainrows(ans):
 for tag,size in [('test',39424),('other',32256),('new',30464)]:
  if tag!='other':
   a=list(read(tag+'meta?'));assert len(a)==len(set(z['task']for z in a))==48
   assert sum(int(z['retained'])>=16 for z in a)==(44 if tag=='test'else 34)
  for z in read(tag+'audit0'):
   assert float(z['assign'])<1.e-9 and float(z['diff'])<1.e-6 and float(z['err'])<1.e-10
  assert len(list(read(tag+'audit0')))==96
  curve=list(read(tag+'curve?'))
  assert len(curve)==dict(new=668,other=1412,test=868)[tag]
  for z in curve:
   near(z['actual'],z['pred'],1.e-11);assert float(z['pred'])>=0 and float(z['diff'])<1.e-5
  G=co.defaultdict(lambda:co.defaultdict(dict));L={}
  for r in read(tag+'?'):
   g,m=r['group'],r['method'];k=r['task'],int(r['draw'])
   assert k not in G[g][m];G[g][m][k]=r
   a=r['N'],r['base'],r['face'];assert L.setdefault((g,*k),a)==a
   assert float(r['err'])<1.e-8 and float(r['lo'])>=-1.e-12
   if m in ['node90','pool90','raw90','third','decay','sched','half65']:assert float(r['lo'])>0
   assert float(r['sec'])>=0 and float(r['setup'])>=0
   for j in ['gain','last','p8','p32','p128','p512','p2048']:
    y=float(r['base'])-float(r[j]);assert float(r['face'])-1.e-9<=y<=.251
    if j.startswith('p') and int(j[1:])>=int(r['N']):near(r[j],r['gain'])
  assert len(L)*14==size
  for g,groups in G.items():
   assert len(groups)==14
   A=groups['node90'];T=sorted({k[0]for k in A})
   rep=32 if tag=='other'else 64
   assert {(t,j)for t in T for j in range(rep)}==set(A)
   assert len(T)==dict(newbin=32,newsoft=2,testbin=40,testsoft=4,wild=27,nine=9,soft=4,other=32)[g]
   for method,B in sorted(groups.items()):
    assert B.keys()==A.keys()
    def record(t,ks,changes,crit):
     Z=[B[k]for k in ks];y=sorted(float(r['gain'])for r in Z)
     c=mean(changes);w=crit*st.stdev(changes)/math.sqrt(len(changes))if crit else 0
     ans.append(dict(study=tag,group=g,method=method,task=t,tapes=len(y),length=avg(Z,'N'),
      base=avg(Z,'base'),risk=avg(Z,'base')-mean(y),gain=mean(y),oracle=avg(Z,'base')-avg(Z,'face'),
      delta=c,lower=c-w if crit else '',upper=c+w if crit else '',wins=sum(v>1.e-12 for v in changes),ties=sum(abs(v)<=1.e-12 for v in changes),
      loss=sum(v< -1.e-12 for v in y)/len(y),q10=y[len(y)//10],ms=1000*avg(Z,'sec'),setup_ms=1000*avg(Z,'setup'),
      err=max(float(z['err'])for z in Z),lo=min(float(z['lo'])for z in Z),**{j:avg(Z,j)for j in ['last','p8','p32','p128','p512','p2048']}))
    diffs=[]
    for t in T:
     ks=[(t,k)for k in range(rep)]
     diff=mean(float(A[k]['gain'])-float(B[k]['gain'])for k in ks)
     diffs.append(diff);record(t,ks,[diff],None)
    record('ALL',list(A),diffs,{40:2.022691,32:2.039513,4:3.182446,9:2.306004,2:12.706205,27:2.055529}[len(T)])
def extra(ans):
 bins=['bin'+str(i)for i in range(16)]
 raw={}
 for tag in ['test','new']:
  for r in read(tag+'?'):
   if r['method'] in ['third','sched','quarter','node90','edgequarter','edgets','moss']:
    raw[r['group'],r['method'],r['task'],r['draw']]=r
 meta=list(read('fourmeta?'))
 assert len(meta)==len(set(r['task']for r in meta))==48
 for stage in ('rate','four'):
  S=co.defaultdict(lambda:co.defaultdict(dict))
  for r in read(stage+'?'):
   g=r['group'];m=r['method'];k=(r['task'],r['draw'])
   assert k not in S[g][m];S[g][m][k]=r
   n=int(r['N']);assert n>=16 and float(r['err'])<1e-8 and float(r['lo'])>=-1e-12
   assert min(float(r['sec']),float(r['setup']))>=0
   if m in ['node90','third','sched','c2','c8','c16','ep8','coin8','nomix','mixonly']:
    assert float(r['lo'])>0
    if stage=='four':assert 0<=float(r['z'])<(.53 if m in ('c8','nomix','third','mixonly')else .95)
   near(sum(float(r[b])*(n//16+(i<n%16))for i,b in enumerate(bins))/n,r['gain'],1e-11)
   for field in bins+['gain','last']:
    assert float(r['face'])-1.e-9<=float(r['base'])-float(r[field])<=.251
   if stage=='rate'and m in ('third','sched','quarter','node90'):
    old=raw[g,m,*k]
    for field in ['gain','last','base','face','p8','p32','p128','p512','p2048']:near(r[field],old[field],1e-10)
  assert sum(len(z)for a in S.values()for z in a.values())==(44928 if stage=='rate' else 64*13*sum(int(r['retained'])>=16 for r in meta))
  for g,A in sorted(S.items()):
   assert len(A)==(9 if stage=='rate'else 13)
   a=A['c8'];T=sorted(set(t for t,j in a))
   assert set(a)=={(t,str(j))for t in T for j in range(64)}
   if stage=='rate':
    if g.endswith('bin'):
     for k in a:near(a[k]['gain'],A['coin8'][k]['gain'],1e-12)
    for m in ['edgequarter','edgets','moss']:A[m]={k:raw[g,m,*k]for k in a}
   else:
    assert set(T)=={z['task']for z in meta if int(z['retained'])>=16 and int(z['binary'])==int(g.endswith('bin'))}
   for m,B in sorted(A.items()):
    assert B.keys()==a.keys()
    for k in a:
     for v in ['base','N','face']:near(a[k][v],B[k][v])
    def record(task,keys,diffs,crit=0):
     Z=[B[k]for k in keys];gain=avg(Z,'gain')
     d=mean(diffs);w=crit*st.stdev(diffs)/len(diffs)**.5 if crit else 0.
     ans.append(dict(study=stage,group=g,task=task,method=m,tapes=len(Z),length=avg(Z,'N'),base=avg(Z,'base'),risk=avg(Z,'base')-gain,gain=gain,oracle=avg(Z,'base')-avg(Z,'face'),delta=d,lower=d-w if crit else '',upper=d+w if crit else '',wins=sum(x>1e-12 for x in diffs),ties=sum(abs(x)<=1e-12 for x in diffs),loss=mean(float(z['gain'])< -1e-12 for z in Z),q10=sorted(float(z['gain'])for z in Z)[len(Z)//10],ms=1000*avg(Z,'sec'),setup_ms=1000*avg(Z,'setup'),err=max(float(z['err'])for z in Z),lo=min(float(z['lo'])for z in Z),contraction=max(float(z['z'])for z in Z) if 'z'in Z[0]else '',**{j:avg(Z,j)for j in ['last','p8','p32','p128','p512','p2048']+bins if j in Z[0]}))
    ds=[]
    for t in T:
     ks=[(t,str(j))for j in range(64)]
     d=mean(float(a[k]['gain'])-float(B[k]['gain'])for k in ks);ds.append(d);record(t,ks,[d])
    crit={40:2.022691,32:2.039513,4:3.182446,2:12.706205,38:2.026192}.get(len(T),0)
    assert len(T)==1 or crit
    record('ALL',sorted(a),ds,crit)

def cycle_results(ans):
 from itertools import combinations
 A=co.defaultdict(dict)
 # Rebuild all edge counts and verify the uncompressed expressions in Appendix E.
 refs={}
 for group in ['test','new','four']:
  for z in read(group+'meta?'):
   if int(z['retained'])>=16 and int(z['binary'])==1:refs[group,z['task']]=int(z['retained'])
 pairs=[(i,l,o,z)for g,h in combinations(range(3),2)for i,l in combinations(range(4*g,4*g+4),2)for o,z in combinations(range(4*h,4*h+4),2)]
 def L(g,b):return .5*(1-b)*(mean(g)+.5*mean(p*(1-p)for p in g))
 def H(g,b):
  return .5*sum((p if x else 1-p)*(.5*w*(7/40*(x+p-1)+7/30*(x+g[1-i]-1))+(1-w)*7/30*(x-b))
    for i,p in enumerate(g)for x,w in [(0,23/60),(1,37/60)])
 def follow(t,q,u,a,b,res):
  w=(125*q+1.5)/128
  res[t]+=u*(w-.5)*(a-b)/4
  if t==3:return
  # Project using the normalized kernel vector, with each mass q/2 or (1-q)/2.
  norm=2*(2/q)**2+2*(2/(1-q))**2
  for sign,p,m in [(1,w,a),(-1,1-w,b)]:
   for r,prob in [(0,1-m),(1,m)]:
    follow(t+1,q+sign*1.5*2*(r-1/3)/(norm*(p/2)),u*p*prob,a,b,res)
 for r in read('cycle?'):
  key=r['group'],r['task'];n=int(r['N']);assert refs[key]==n
  k=tuple(int(r[j])for j in 'iloz')
  assert k not in A[key];A[key][k]=r
  x,y,u,v=(int(r[j])for j in 'xyuv')
  assert min(x,y,u,v)>=0 and max(x,y,u,v)<=n
  if int(r['ucb_num'])<0:
   bound=(max(abs(x-v),abs(u-y))+max(abs(x-u),abs(v-y)))/(4*n)
   assert -float(r['ucb4'])<.000016*bound
  assert min(float(r[t]) for t in ['c8_3','c8_4','match3','match4'])>=0
  g,h=(x/n,y/n),(u/n,v/n);a,b=mean(g),mean(h);d=a-b
  near(r['ucb4'],d*(L(g,b)-L(h,a))/4,1e-14)
  near(r['ts3'],d*(7*d/60+(H(g,b)-H(h,a))/2)/4,1e-14)
  near(r['ucb4'],int(r['ucb_num'])/(128*n**4),1e-16)
  near(r['ts3'],int(r['ts_num'])/(14400*32*n**3),1e-16)
  near(r['match3'],d*d/8);near(r['match4'],d*d*(1+.5*(1-a)*(1-b))/4)
  sums=[0.]*4;follow(0,.5,1.,a,b,sums)
  near(r['c8_3'],sum(sums[:3]),1e-14);near(r['c8_4'],sum(sums),1e-14)
 assert set(A)==set(refs) and len(A)==110 and all(set(U)==set(pairs)for U in A.values())
 assert sum(int(r['x'])+int(r['y'])==int(r['u'])+int(r['v'])for U in A.values()for r in U.values())==3160
 assert sum(0<8974*abs(int(r['x'])+int(r['y'])-int(r['u'])-int(r['v']))<49*int(r['N'])for U in A.values()for r in U.values())==784
 for g in ['test','new','four','ALL']:
  z=[r for key in sorted(A)if g=='ALL'or key[0]==g for r in A[key].values()]
  for method in ['ucb4','ts3','c8_3','c8_4','match3','match4']:
   bad=[r for r in z if float(r[method])<0]
   ans.append(dict(study='cycle',group=g,method=method,task='ALL',length=int(method[-1]),gain=avg(z,method),cycles=len(z),negative=len(bad),affected=len(set((r['group'],r['task'])for r in bad)),worst=min(float(r[method])for r in z)))

def summary():
 ans=[]
 mainrows(ans)
 cells=co.defaultdict(list)
 for r in read('dev?'):
  assert int(r['valid'])==1 and float(r['err'])<1e-8 and float(r['lo'])>0
  cells[r['method'],r['eta']].append(r)
 assert len(cells)==30
 for (met,eta),Z in sorted(cells.items()):
  assert len(Z)==432
  ans.append(dict(study='dev',group='wild',task='ALL',method=met,tapes=len(Z),rate=eta,gain=avg(Z,'gain'),ms=1000*avg(Z,'sec'),last=avg(Z,'last')))
 G=co.defaultdict(list)
 for r in read('graph?'):
  k=tuple(int(r[v])for v in ['n','m','graph','mode','T','t'])+(float(r['delta']),)
  near(float(r['gain'])+float(r['regret']),k[5]*(float(r['best'])-float(r['base']))/4,2.e-8)
  assert float(r['err'])<1.e-8 and float(r['low'])>0
  G[k].append((float(r['gain']),float(r['regret']),float(r['err']),float(r['low']),float(r['sec']),float(r['current']),r['seed']))
 assert sum(len(z)for z in G.values())==194688
 for (n,m,g,mode,T,t,d),Z in sorted(G.items()):
  assert len(Z)==len(set(z[-1]for z in Z))==(2048 if n==4 else 40)
  gain=[z[0]for z in Z]
  avgk=lambda j:mean(z[j]for z in Z)
  ans.append(dict(study='graph',group=['cycle','bipartite','tripartite'][g],method=['node90','third','sched'][mode],n=n,m=m,tapes=len(Z),length=t,rate=d,gain=mean(gain),se=st.stdev(gain)/len(gain)**.5,regret=avgk(1),err=max(z[2]for z in Z),lo=min(z[3]for z in Z),ms=1000*avgk(4),last=avgk(5)))
 Q=list(read('gbp0'));assert len(Q)==200
 for r in Q:
  near(r['rel_min'],r['bound'],1e-8);near(r['signal'],float(r['exact_drift'])/.9)
  assert float(r['fixed_bal'])<1e-10 and float(r['fixed_low'])>0 and float(r['rel_observed'])>=float(r['bound'])-1e-8
  ans.append(dict(study='gbp',group=r['case'],n=r['n'],m=r['m'],task=r['seed'],rate=r['rho'],length=r['it'],lo=r['fixed_low'],err=r['fixed_bal'],raw_err=r['raw_bal'],fraction=r['rel_min'],ms=1000*float(r['total_sec']),direct_ms=1000*float(r['direct_sec'])))
 extra(ans)
 cycle_results(ans)
 out=io.StringIO()
 w=csv.DictWriter(out,fieldnames=list(dict.fromkeys(k for r in ans for k in r)),lineterminator='\n')
 w.writeheader()
 for r in ans:w.writerow({k:format(x,'.10g')if isinstance(x,float)else x for k,x in r.items()})
 return out.getvalue()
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
