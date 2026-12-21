"""Rebuild the transfer tables and check the paired experimental records. Python 3.11."""
from pathlib import Path
import csv,glob,math,io,statistics as st,collections as co,hashlib,sys
assert __debug__
here=Path(__file__).resolve().parent
root=here if (here/'results').exists() else here.parent
data=root/'results/shift'
def read(tag):
 for p in sorted(data.glob('linden-'+tag+'.csv')):
  with p.open()as h:yield from csv.DictReader(h)
def sha(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def check(p):
 lines=p.read_text().splitlines()
 for l in lines:
  h,t=l.split(None,1);f=(root/t).resolve()
  assert f.is_relative_to(root)and f.is_file()and sha(f)==h,t
 return len(lines)
def mean(x):
 x=list(x);return math.fsum(x)/len(x)
def avg(z,v):return mean(float(r[v])for r in z)
def near(x,y,t=1.e-9):assert abs(float(x)-float(y))<t,(x,y)
def audit():
 a=list(read('accounting'));v=list(read('verified'))
 assert len(a)==len(set(r['id']for r in a))==8
 assert all(r['job_state']=='F' and int(r['Exit_status'])==0 for r in a)
 assert len(v)==len(set(r['manifest']for r in v))==16
 for r in v:
  p=root/r['manifest'];assert sha(p)==r['digest']and int(r['rows'])==int(r['verified'])==check(p)
 print('Eight terminal jobs, 16 compute manifests verified')
def summary():
 ans=[];Q={};meta={}
 files=list(read('get0'))
 assert len(files)==len(set(r['task']for r in files))==48 and all(r['status']=='available'for r in files)
 for tag,nt in [('prompt',57),('tab',48),('route',6)]:
  a=list(read(tag+'meta?'));assert len(a)==len(set(z['task']for z in a))==nt
  assert all(z['included']=='1' for z in a)
  assert set(range(nt))=={int(z['j'])for z in a}
  if tag=='tab':assert {r['task']for r in a}=={r['task']for r in files}
  else:assert sum(int(z['retained'])for z in a)==(14042 if tag=='prompt'else 2100)
  meta[tag]={r['task']:int(r['retained'])for r in a}
 meta['vote']=meta['tab']
 diag=co.defaultdict(list)
 for r in read('check?'):
  assert 0<=float(r['error'])<1e-9 and 0<=float(r['update'])<1e-7
  assert 0<=float(r['alpha'])<=.2 and min(float(r[v])for v in ['ref','bonus'])>=0
  near(float(r['true']),float(r['ref'])+float(r['bonus']))
  diag[r['group'],float(r['lam'])].append(r)
 assert sum(map(len,diag.values()))==3324
 oracles=list(read('proxy0'));assert len(oracles)==18
 for z in oracles:
  assert -1e-9<=float(z['oracle'])-float(z['proxy'])<=2*math.sqrt(1/6)*float(z['err'])+1.e-10
 refs={'c8','third','node90','rank','sham','step','edgeboost','ucb','edgequarter','edgets','pred','warm','moss','quarter','rawmatch','pilot'}
 fields='gain mse mse0 wait wait0 maxsec maxsec0 bill tokens sec setup base oracle p8 p32 p128 p512 p2048 final'.split()
 for g in ['prompt','tab','vote','route']:
  task=sorted(meta[g])
  groups=co.defaultdict(lambda:co.defaultdict(dict))
  for tag in (['tab?' if g=='vote'else g+'?','step?']+(['cdf0']if g=='route'else [])):
   for r in read(tag):
    if r['group']!=g:continue
    m=r['method'];T=int(r['T']);l=float(r['lam']);k=(r['task'],int(r['draw']))
    assert T==meta[g][k[0]]and min(float(r[z])for z in 'lo sec setup mse'.split())>=0
    assert float(r['err'])<1.e-8 and 0<=float(r['zmax'])<1
    assert all(math.isfinite(float(r[z]))for z in fields)
    near(r['base'],float(r['mse0'])+l*float(r['wait0']));near(r['gain'],float(r['base'])-float(r['mse'])-l*float(r['wait']))
    near(r['bill'],r['usd0']);near(r['tokens'],r['tokens0'],1.e-5)
    assert float(r['gain'])<=float(r['oracle'])+1.e-9
    for t in [8,32,128,512,2048]:
     if t>=T:near(r['gain'],r['p'+str(t)])
    if tag=='step?':
     assert 1-1.e-8<=float(r['mult'])<=4+1.e-8
     if m in ('optimal','fixed','pooled'):assert float(r['zmax'])<=.80000001
    if m in ('c8','third','node90','rank','sham','step','edgeboost','scalar','optimal','pooled','fixed','poolbase'):assert float(r['lo'])>0
    if tag=='step?'and m=='c8'or tag=='cdf0'and m=='pred':
     for v in fields:
      if v not in ('sec','setup'):near(r[v],groups[l][m][k][v],1.e-10)
     continue
    assert k not in groups[l][m]
    groups[l][m][k]=r
  assert set(groups)==({0.,.25,1.}if g=='route'else {0.})
  for l,A in sorted(groups.items()):
   base=A['c8'];anchor=A['quarter']
   assert set(A)==refs|{'scalar','optimal','fixed','pooled','poolbase'}|({'lagpilot','cdf','cdfonly'} if g=='route'else set()),set(A)
   assert set(base)=={(t,j)for t in task for j in range(64)}
   D=diag[g,l];assert set(r['task']for r in D)==set(task)
   if g=='route':
    for r in oracles:
     if float(r['lam'])==l:near(r['oracle'],base[r['task'],0]['oracle'])
   for m,B in sorted(A.items()):
    assert set(B)==set(base)
    for k,r in B.items():
     near(r['base'],base[k]['base']);near(r['oracle'],base[k]['oracle'])
    def record(t,K,delta,c8,crit=0):
     Z=[B[k]for k in K];y=sorted(float(r['gain'])for r in Z)
     d=mean(delta);w=crit*st.stdev(delta)/math.sqrt(len(delta))if crit else 0
     f=mean(c8);v=crit*st.stdev(c8)/math.sqrt(len(c8))if crit else 0
     e=dict(group=g,lam=l,method=m,task=t,n=len(delta),tapes=len(K),T=avg(Z,'T'),**{z:avg(Z,z)for z in fields},
       vs_quarter=d,low=d-w if crit else '',high=d+w if crit else '',wins=sum(x>1.e-12 for x in delta),ties=sum(abs(x)<=1.e-12 for x in delta),
       vs_c8=f,lower=f-v if crit else '',upper=f+v if crit else '',q10=y[len(y)//10],negative=sum(x< -1e-12 for x in y)/len(y),
       ms=1000*(avg(Z,'sec')+avg(Z,'setup')),max_err=max(float(z['err'])for z in Z),max_z=max(float(z['zmax'])for z in Z),
       multiplier=avg(Z,'mult') if 'mult' in Z[0]else '')
     if m=='rank' and t=='ALL':
      e.update(audits=len(D),bonus_ratio=avg(D,'bonus')/avg(D,'ref'),update_err=max(float(r['update'])for r in D),drift_err=max(float(r['error'])for r in D))
     if g=='route' and m=='cdf' and t=='ALL':e.update(oracle_proxy=avg([r for r in oracles if float(r['lam'])==l],'proxy'))
     ans.append(e)
    ds=[];cs=[]
    for t in task:
     ks=[(t,i)for i in range(64)]
     d=mean(float(B[k]['gain'])-float(anchor[k]['gain'])for k in ks)
     f=mean(float(B[k]['gain'])-float(base[k]['gain'])for k in ks)
     ds.append(d);cs.append(f);record(t,ks,[d],[f])
    record('ALL',sorted(B),ds,cs,{57:2.003241,48:2.011741,6:2.570582}[len(task)])
 out=io.StringIO()
 w=csv.DictWriter(out,fieldnames=list(dict.fromkeys(k for r in ans for k in r)),lineterminator='\n')
 w.writeheader()
 for r in ans:w.writerow({k:format(x,'.11g')if isinstance(x,float)else x for k,x in r.items()})
 return out.getvalue()
if __name__=='__main__':
 if 'summary' in sys.argv:
  (data/'linden-stats0.csv').write_text(summary())
 else:
  check(root/'SHA256SUMS');audit()
  assert summary()==(root/'summary.csv').read_text()==(data/'linden-stats0.csv').read_text()
  print('All task and cohort statistics recomputed. Paired controls, phases, costs and drift audits passed.')
