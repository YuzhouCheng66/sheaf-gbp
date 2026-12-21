"""Replay public summaries and check HPC receipts. No external packages or raw data required."""
from prismsum import *
import prismsum,prismfieldcheck,prismchallenge
def audit():
 files=hashes('prism')
 manifest=table('sealed')
 assert len(manifest)==28 and {Path(z['manifest'])for z in manifest}==set(root.glob('prism-*.sha256'))
 for z in manifest:
  f=Path(z['manifest'])
  assert z['rows']==z['verified'] and int(z['rows'])==len(f.read_text().splitlines()) and z['digest']==hashlib.sha256(f.read_bytes()).hexdigest()
 J=acct('prism')
 assert len(J)==14 and all(z['job_state']=='F' and z['Exit_status']=='0'and Path('hpc/'+z['Job_Name'][3:]+'.pbs')in files for z in J)
 assert sum(int(v['verified'])for v in manifest)==290
 d=Path('phase-prism.sha256')
 for row in d.read_text().splitlines():
  h,f=row.split(None,1)
  assert not Path(f).is_absolute() and '..' not in Path(f).parts
  assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h,f
 X=table('panel')
 assert len(X)==60 and sum(int(z['test'])for z in X if z['tag']=='llm')==10394
 assert [(int(z['n']),int(z['test']))for z in X if z['tag']=='tau']==[(27,20),(33,23),(49,27)]
 assert len(table('pre'))==267 and len(table('intake'))==32 and len(table('extra'))==1
def mechanisms():
 tr=table('tree');valid=[r for r in tr if int(r['expected'])>0]
 assert len(tr)==472 and len(valid)==456 and all(r['rank_ok']=='1'and r['rank_1e9']==r['expected']==r['rank_1e13']for r in tr)
 assert max(float(r['max_identity_gap'])for r in tr)<1.e-12
 print('matched median',*[st.median(float(r[k])for r in valid)for k in ['sparse_fraction','all_fraction']])
 w,s=table('weak'),table('stable')
 assert len(w)==672 and len(s)==784
 for z in s+w:
  assert z['expected']==z['covcheck']==z['full']==z['fullw'] and z['pw']==z['p']
 assert all(z['expected']==z['small']==z['half']for z in w)
 assert all(float(z['direct'])<1.e-12 and float(z['gap6'])<1.e-5 for z in s)
 key0=lambda x:tuple(x[k]for k in ['topology','m','mode','rep'])
 lookup={key0(z):z for z in s};assert len(lookup)==len(s)
 for z in w:
  v=lookup[key0(z)]
  assert abs(float(z['gap'])-float(v['gap2']))<1.e-7
  assert len(z['slopes'].split())==int(z['expected'])
 print('weak failures at .1 gap',sum(float(z['gap'])>.1 for z in w),'max gaps',*[max(float(z['gap'+str(k)])for z in s)for k in [2,4,6]])
 print('relative affine and corrected residual medians',*[st.median(float(z[k])for z in s)for k in ['fracd','errord','frach','errorh']])
 rows=[]
 for mode in ['zero','junctions','tips','endpoints','middle','all','cancel','pooled']:
  L=[z for z in s if z['mode']==mode or mode=='pooled']
  rows.append(dict(mode=mode,n=len(L),p=sum(int(z['p'])for z in L),k=sum(int(z['expected'])for z in L),**{k:st.median(float(z[k])for z in L)for k in ['fracd','errord','fracq','errorq','frach','errorh']},**{'max'+k:max(float(z[k])for z in L)for k in ['gap2','gap4','gap6','direct']}))
 put('regimes',rows)
 R=table('angles');assert len(R)==5472;ads=[]
 for j in ['direct','witness','random','greedy','cubic']:
  L=[z for z in R if z['arm']==j]
  assert len(L)==456*(8 if j=='random'else 1)
  for z in L:
   d=list(map(float,z['spectrum'].split()));r=len(d);a=float(z['a2'])
   assert r==int(z['rank']);check(st.mean(d),z['overlap'])
   for t in ['p1','1','10','100']:
    n=int(z['n'+t]);loss=[(1-a*x)/(1+(n-1)*a*x)for x in d]
    check(sum(loss)/r,z['latent'+t]);check(sum(1-x+x*h for x,h in zip(d,loss))/r,z['deploy'+t])
  ads.append(dict(method=j,**{k:mean(L,k)for k in 'terms minimum overlap fraction latent1 latent10 deploy10 deploy100'.split()}))
 put('anglesummary',ads)
 stars=table('star');assert len(stars)==180
 for z in stars:
  a=1/int(z['den']);check(z['D'],4*a**6*(1-a*a)/((1+2*a*a)*(1+3*a*a)))
  assert all(0.<=float(z[k])<=1. for k in ['empirical','optimal']) and int(z['reps'])==40000
 stats=[]
 for f in [.0625,.25,1.,4.,16.]:
  L=[z for z in stars if float(z['factor'])==f];assert len(L)==36
  stats.append(dict(factor=f,empirical=mean(L,'empirical'),optimal=mean(L,'optimal')))
 put('starsummary',stats)
if __name__=='__main__':
 if len(sys.argv)!=1:raise SystemExit("Run prismverify.py with no arguments")
 audit();mechanisms()
 prismsum.main();prismfieldcheck.main();prismchallenge.main();prismchallenge.probes()
 print('PRISM verified: public receipts, projections, summaries, paired contrasts, job records')
