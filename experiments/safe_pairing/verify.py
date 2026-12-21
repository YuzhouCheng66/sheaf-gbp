"""Rebuild the transfer tables and check the paired experimental records. Python 3.11."""
from pathlib import Path
import csv,glob,math,io,statistics as st,collections as co,hashlib,sys
if not __debug__:raise RuntimeError('Verification requires Python assertions. Run without -O or -OO.')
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
 assert len(a)==len(set(r['id']for r in a))==14
 assert all(r['job_state']=='F' and int(r['Exit_status'])==0 for r in a)
 assert len(v)==len(set(r['manifest']for r in v))==28
 for r in v:
  p=root/r['manifest'];assert sha(p)==r['digest']and int(r['rows'])==int(r['verified'])==check(p)
 print('Fourteen successful jobs, 28 compute manifests verified')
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
def certify(n,k,den):
 # interval [i/6144,(i+1)/6144]; certify contiguous runs with one tail evaluation
 from functools import lru_cache
 @lru_cache(None)
 def num(i):
  p=6144-i
  return sum(math.comb(n,j)*p**j*(12288-p)**(n-j)for j in range(k,n+1))
 rhs=6144*12288**n
 def covers(i,h):
  if h*den*num(i)<=rhs:return True
  if h==i+1:return False
  m=(h+i)//2
  return covers(i,m)and covers(m,h)
 return covers(0,4096)
def extra():
 from fractions import Fraction as F
 from itertools import product,permutations
 R=list(read('joint0'));K=list(read('gate?'));Z=list(read('aligned0'))
 assert len(Z)==32
 for n,r in enumerate(Z,1):
  assert int(r['n'])==n
  val=F(n,2*(n+1))**n/(2*(n+1))
  assert val==F(int(r['num']),int(r['den']))
  near(float(val),r['eps'],1e-22)
 for z in [F(1,128),F(1,256),F(0)]:
  u=F(1,64);a=[u,-u,0];b=[u+z,-u+z,-2*z]
  dot=lambda x,y:sum(i*j for i,j in zip(x,y))
  assert (dot(a,a)*dot(b,b)-dot(a,b)**2)*F(16,81)==64*u*u*z*z/27
 # Symmetric trilinear polynomial computed using integer dot products on pairs
 # of basis columns of 3I-J.
 corners=list(product(range(3),(-1,1),(-1,1)))
 mini=0
 for t in product(corners,repeat=3):
  shift=[0,0,0]
  for (i,a,d),(j,b,e),(l,c,f) in permutations(t):
   coef=(a*e*f-d*b*f+d*b*c-a*e*c)*(9*(j==l)-3)
   for s in range(3):shift[s]+=coef*(3*(i==s)-1)
  assert sum(shift)==0
  mini=min(mini,*shift)
 assert mini==-72
 assert len(R)==2970 and len(K)==4*len(R)
 assert len({(r['task'],r['subset'])for r in R})==2970
 assert len({(r['task'],r['subset'],r['eps'])for r in K})==len(K)
 for r in R:
  a,b=[[float(r[l+str(i)])for i in range(3)]for l in 'ab']
  u,v=[[(x-mean(q))*2/3 for x in q]for q in (a,b)]
  det=sum((u[i]*v[j]-u[j]*v[i])**2 for i in range(3)for j in range(i))
  near(det,r['det'],1e-16)
  near(9*det/32,r['bothA'],1e-16);near(9*det/16,r['bothB'],1e-16)
  near(sum(i*(i+j/2)for i,j in zip(u,v))/8,r['weightedA'],1e-14)
  near(sum(j*(i+j/2)for i,j in zip(u,v))/4,r['weightedB'],1e-14)
  assert 0<=float(r['err'])<3e-18
 assert sum(float(r['weightedA'])< -1e-12 for r in R)==524
 assert sum(float(r['weightedB'])< -1e-12 for r in R)==1028
 assert sum(min(float(r['weightedA']),float(r['weightedB']))< -1e-12 for r in R)==1552
 near(avg(R,'bothA'),1.25333162065e-7,1e-16)
 assert 4.5*avg(R,'bothA')<5.65e-7
 keys={(r['task'],r['subset']):int(r['N'])for r in R}
 assert len(set(i[0]for i in keys))==6
 cert=set()
 for r in K:
  assert int(r['T'])==keys[r['task'],r['subset']]
  assert 0<=int(r['accepted'])<=int(r['draws'])==64
  m=int(r['n']);k=int(r['cut']);e=F(r['eps'])
  assert m==int(r['T'])//3
  if e==1:assert k==0 and int(r['accepted'])==64
  else:
   assert e.numerator==1 and float(r['bound'])<=float(e)<float(r['prev'])
   cert.add((m,k,e.denominator))
 assert len(cert)==6
 for n,k,d in sorted(cert):
  assert certify(n,k,d)and not certify(n,k-1,d)
 fast=list(read('fast?'));assert len(fast)==855
 assert all(int(r['changed'])==0 and float(r['max_q'])<1e-8 and float(r['max_log'])<1e-8 for r in fast)
 print('All 6 thresholds certified with integers, 1728 corners, 2970 panels, 11880 test rows, 32 cycle values and 855 timing pairs checked.')
 out=io.StringIO()
 w=csv.writer(out,lineterminator='\n')
 w.writerow(['task','design','period','panels','histories','accepted','mse_reduction','wait_reduction','mse_losses','wait_losses','mean_maximin_oracle'])
 for t in ['ALL']+sorted(set(r['task']for r in R)):
  q=[r for r in R if t in ('ALL',r['task'])]
  assert len(q)==(2970 if t=='ALL'else 495)
  for label,a,b,f,g in [('cubic','bothA','bothB',1,1),('ceiling','bothA','bothB',4.5,9),('weighted','weightedA','weightedB',1,1)]:
   w.writerow([t,label,'round4',len(q),'exact','',f*avg(q,a),g*avg(q,b),sum(float(r[a])< -1e-12 for r in q),sum(float(r[b])< -1e-12 for r in q),avg(q,'oracle')])
  w.writerow([t,'hold cubic','full',len(q),'exact','',*[mean(float(r[key])*(1-3/int(r['N']))for r in q)for key in ['bothA','bothB']],0,0,''])
  for e in ['1.0','0.01','0.001','0.0001']:
   z=[r for r in K if r['eps']==e and t in ('ALL',r['task'])]
   assert len(z)==len(q)
   w.writerow([t,'no test' if e=='1.0' else e,'full',len(z),len(z)*64,sum(int(r['accepted'])for r in z),avg(z,'mse'),avg(z,'delay'),'','',''])
 return out.getvalue()
def extension():
 import cert
 cert.main()
 L=list(read("long?"));M=list(read("mixed?"));R=list(read("joint0"))
 assert len(L)==5940 and len(M)==11880
 keys={(r['task'],r['subset']):r for r in R}
 for b in ['1','4']:
  q=[r for r in L if r['b']==b]
  assert len(q)==2970 and {(r['task'],r['subset'])for r in q}==set(keys)
  for r in q:
   p=keys[r['task'],r['subset']]
   assert r['N']==p['N'] and int(r['draws'])==64 and float(r['minimum'])>0
   near(r['det'],p['det'],1e-15)
   for k,v in [('mse','coeff'),('lastmse','finalcoeff')]:
    near(r[k],float(r[v])*float(p['det'])/4,1.e-13)
    near(r[k.replace('mse','delay')],2*float(r[k]),1.e-14)
   sig=float(r['sigma']);z=sig/(sig+2/3/math.sqrt(6))
   for t in [5,10,int(r['N'])]:near(r['a4_'+(str(t)if t<20 else 'last')],min(1,2*t*(t-1)*z*z))
 out=io.StringIO()
 w=csv.writer(out,lineterminator='\n')
 w.writerow(['model','N','panels','mse','wait','last_mse','drift_se','raw_mse','raw_se','accepted','accepted_mixed','bound5','bound10','bound_last'])
 for label,c in zip(('fixed','preplanned','adaptive'),(27/16,243/128,81/32)):
  w.writerow([label,4,len(R),avg(R,'det')*c/4,avg(R,'det')*c/2]+['']*9)
 for b in ['1','4']:
  for n in ['ALL','50','500']:
   q=[r for r in L if r['b']==b and n in ('ALL',r['N'])]
   def se(k):return math.sqrt(math.fsum(float(r[k])**2 for r in q))/len(q)
   w.writerow(['block'+b,n,len(q),avg(q,'mse'),avg(q,'delay'),avg(q,'lastmse'),se('semse'),avg(q,'raw'),se('seraw'),'','',*[avg(q,'a4_'+j)for j in ['5','10','last']]])
 g={(r['task'],r['subset'],r['eps']):r for r in read('gate?')}
 for e in ['0.0001','0.001','0.01','1.0']:
  q=[r for r in M if r['eps']==e];assert len(q)==2970 and {(r['task'],r['subset'])for r in q}==set(keys)
  for r in q:
   p=g[r['task'],r['subset'],e]
   for f in 'n cut T draws bound h'.split():assert r[f]==p[f]
   assert 0<=int(r['acceptedmix'])<=min(int(r['mixed']),int(r['accepted']))<=max(int(r['mixed']),int(r['accepted']))<=64
  w.writerow(['mixed-'+e,'ALL',len(q),avg(q,'mse'),avg(q,'delay'),'','','','',sum(int(r['accepted'])for r in q),sum(int(r['acceptedmix'])for r in q),'','',''])
 print('Full horizon and mixed policies verified.')
 return out.getvalue()
def save():
 (root/'extension.csv').write_text(extension())
 (root/'summary.csv').write_bytes((data/'linden-stats0.csv').read_bytes())
 (root/'panels.csv').write_text(extra())
if __name__=='__main__':
 import argparse
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('--panels',action='store_true',help='skip rebuilding the 12-model transfer summary')
 args=parser.parse_args()
 print(check(root/'SHA256SUMS'), 'files checked')
 audit()
 assert check(data/'linden-optcode.sha256')==3
 assert list(read('failures'))[0]['replacement']=='lp'
 assert extension()==(root/'extension.csv').read_text()
 assert extra()==(root/'panels.csv').read_text()
 if args.panels:sys.exit(0)
 assert summary()==(root/'summary.csv').read_text()==(data/'linden-stats0.csv').read_text()
 print('All transfer summaries recomputed from raw records.')
