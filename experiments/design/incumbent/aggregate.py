"""Aggregate a fresh full replay from its scratch directory. Requires Python 3.11+."""
from pathlib import Path
import statistics as st,collections as co,hashlib,csv,math
assert __debug__
root=Path(__file__).resolve().parent
data=root/'results/shift'
def rows(name):
 return [r for p in sorted(data.glob('aspen-'+name+'.csv'))for r in csv.DictReader(p.open())]
def near(a,b,tol=1e-8):
 assert abs(float(a)-float(b))<=tol,(a,b)
def val(r,k):return float(r[k])
def av(a,k):return st.mean(val(r,k)for r in a)
from itertools import groupby
import io
if not data.exists():data=root.parent/'results/shift'
def mean(x):return math.fsum(x)/len(x)
def groups():
 # Each record array is reduced separately. Retain tape alignment within each method.
 refs={};paths={};initial={}
 for tag,count in dict(local=88128,fresh=296064,away=651456,across=322560,same=168480,factor=184320,edge=25344,restart=45056).items():
  H=co.defaultdict(list);n=0
  for f in sorted(data.glob('aspen-'+tag+'?.csv')):
   with f.open()as handle:
    for r in csv.DictReader(handle):
     n+=1
     group=r.get('group','wild'if tag=='away'else'nine');t=r['task'];order=r['stream']
     j=int(r['draw']);k=r.get('source','');plan=r.get('plan','cold'if k=='cold'else'peel');method=r['method']
     gain=float(r['gain']);D=float(r['base']);assert -1.e-10<=D-gain<=.251
     sec=1000*float(r['sec']);assert sec>=0
     if tag in ('local','fresh'):
      near(r['risk'],D-gain,1.e-10);assert float(r['balance'])<1e-8
     if tag=='factor' and group.startswith('new') and order=='iid' and method=='moss':
      paths[t,j,plan]=gain
     if tag=='edge':
      if method in ('match','perm','repeat'):near(paths.pop((t,j,method)),gain,1.e-12)
      assert gain<=D-float(r['face'])+1.e-10
      if method=='oracle_face':near(gain,D-float(r['face']))
      if method in ('match','perm','repeat'):near(r['p8'],0,1.e-10)
     if tag=='restart':
      k0=t,j,method,plan[-1]
      near(initial.setdefault(k0,r['early']),r['early'],1.e-12)
      assert gain<=D-float(r['face'])+1.e-10
     if tag=='factor':
      near(float(r['var'])+float(r['within']),r['V'],1e-10)
      assert float(r['err'])<1e-9
      if plan=='match':near(r['energy'],7/48)
     key=(group,order,k,t,j)
     if tag in ('away','across') and plan=='peel'and method=='moss':
      assert key not in refs;refs[key]=gain
     if tag=='same':
      assert float(r['first'])>=float(r['repeat'])-1e-9 and float(r['var'])<=float(r['V'])+1e-9
      if plan=='peel'and method=='moss':near(refs.pop(key),gain,1.e-12)
     extra=float(r.get('pure',0));var=float(r.get('var',0));energy=float(r.get('V',0))
     pre=1000*(float(r.get('fit',0))+float(r.get('prep',0))+float(r.get('setup',0)))
     H[group,order,plan,method,t].append(((k,j),gain,D,sec,extra,var,energy,pre,float(r.get('best',r.get('opt',0))),int(r['N'])))
  assert n==count,(tag,n)
  if tag=='same':assert not refs
  if tag=='edge':assert not paths
  yield tag,H
def stats(tag,G):
 a=[]
 names=sorted({k[:4]for k in G})
 def record(g,l,p,m,Z,ref='D'):
  n=len(Z);assert n==dict(nine=9,wild=27,other=32,soft=4,newbin=40,newsoft=4)[g]
  def save(task,L,h):
   y=sorted(r[1]for r in L);d=mean(h);R=len(h);N=len(y)
   ci=({4:3.182446,9:2.306004,27:2.055529,32:2.039513,40:2.022691}[R]*st.stdev(h)/R**.5)if R>1 else 0
   def avg(i):return mean([r[i]for r in L])
   base=avg(2);V=avg(6)
   a.append(dict(study=tag,group=g,stream=l,plan=p,method=m,reference=ref,task=task,tasks=R,tapes=N,length=avg(9),comparator=base,risk=base-d,gain=d,lower=d-ci if R>1 else '',upper=d+ci if R>1 else '',wins=sum(x>1.e-12 for x in h),ties=sum(abs(x)<=1.e-12 for x in h),loss=sum(x< -1.e-12 for x in y)/N,q10=y[N//10],direct=avg(4)if tag not in ('same','factor','edge','restart') else '',best=avg(8)if tag not in ('same','edge')else '',ms=avg(3),fit_ms=avg(7),W=avg(5)if tag in ('same','factor')else '',V=V if tag in ('same','factor')else '',fraction=avg(5)/V if V>1.e-14 else ''))
  means=[]
  for t,z in sorted(Z.items()):
   v=mean([r[1]for r in z]);means.append(v);save(t,z,[v])
  save('ALL',[r for z in Z.values()for r in z],means)
 for g,l,p,m in names:
  Z={k[4]:v for k,v in G.items()if k[:4]==(g,l,p,m)}
  num={'local':32,'fresh':128 if g=='nine'else 48,'edge':64,'restart':64,'factor':64 if g.startswith('new')else 32}.get(tag,(16 if g=='wild'else 64)*(1 if p=='cold'else (26 if g=='wild'else 8)))
  for z in Z.values():assert len(z)==len(set(r[0]for r in z))==num,(tag,g,p,m,num,len(z))
  record(g,l,p,m,Z)
  comparisons=[]
  if m=='moss':
   if tag in ('local','fresh')and p=='cap2':comparisons=[(p,'reciprocal'),(p,'ucb'),('raw','ucb')]
   if tag in ('away','across')and p=='peel':comparisons=[('raw','moss'),('raw','ucb'),('random','moss')]
   if tag=='same':comparisons=[(p,'ucb'),(p,'ts')]
  if tag=='factor'and p=='match':comparisons=[('perm',m),('repeat',m)]
  if tag=='restart'and p.startswith('vertex'):comparisons=[(x+p[-1],m)for x in ['fixed','pool8','pool2']]
  if tag=='edge'and m=='match':comparisons=[(p,w)for w in ['pilot','edgeucb','edgequarter','edgets','oracle_arm','oracle_face']]
  for v,w in comparisons:
   C={}
   for t,z in Z.items():
    B={r[0]:r for r in G[g,l,v,w,t]}
    C[t]=[(r[0],r[1]-B[r[0]][1],r[2]-B[r[0]][1],*r[3:])for r in z]
   record(g,l,p,m,C,v+'/'+w)
 return a
def summary():
 ans=[]
 for tag,G in groups():ans.extend(stats(tag,G));del G
 P=co.defaultdict(list)
 for r in rows('edge?'):P[r['group'],r['method']].append(r)
 for (g,met),L in sorted(P.items()):
  for k in (8,9,16,32,64,128,256,512,1024):
   ans.append(dict(study='prefix',group=g,method=met,length=k,task='ALL',tapes=len(L),gain=av(L,'p'+str(k))))
 z=rows('moment?');assert len(z)==116
 for r in z:
  near(r['V'],val(r,'B')+val(r,'U'),1.e-12)
  near(r['pred'],val(r,'B')*2/9+val(r,'U')*5/27,1e-12)
  assert val(r,'lowest')>=-1.e-10 and int(r['reps'])==1024
  ans.append(dict(study='moment',group=r['group'],task=r['task'],length=r['N'],tapes=r['reps'],V=r['V'],W=r['sample'],predicted=r['pred'],se=r['se'],first=r['first'],repeat=r['repeat']))
 from fractions import Fraction as Q
 cert=rows('cert0');assert len(cert)==140
 for z in cert:
  d=Q(z['delta'])*{'plus':1,'minus':-1,'null':0}[z['law']]
  n=int(z['T']);v=Q(z['exact']);near(v,z['gain'],1.e-16)
  if d>=0 and z['method']=='edgets'and n==3:
   assert v==d/4*(Q(161,480)*d-Q(49,57600)*(1-d)**2)
  if d>=0 and z['method']=='ucb4'and n==4:
   a=(1+d)/2;b=1-a
   assert v==d/8*(a*(a+d*(1-d)/4)-b*(b+b*(1-b)/2))
  ans.append(dict(study='cert',group=float(d),method=z['method'],length=n,gain=float(v)))
 S=rows('stress?');assert len(S)==2700
 for k in sorted(set((r['T'],r['law'],r['delta'],r['method'])for r in S)):
  n,z,w=0,0,0
  for r in S:
   if (r['T'],r['law'],r['delta'],r['method'])!=k:continue
   l=int(r['reps']);n+=l;z+=val(r,'sumA');w+=val(r,'sumA2')
   near(r['gain'],val(r,'law')*val(r,'delta')/4*(val(r,'sumA')/l-int(r['T'])/2),1.e-10)
  assert n==10240
  delta=int(k[1])*float(k[2]);mu=z/n
  ans.append(dict(study='stress',group=delta,method=k[3],length=k[0],tapes=n,gain=delta/4*(mu-int(k[0])/2),se=abs(delta)/4*math.sqrt(max(0,w-z*z/n)/(n-1)/n),fraction=mu/int(k[0])))
 C=rows('cycle?');assert len(C)==1152
 for k in sorted(set((r['T'],r['law'],r['method'])for r in C)):
  x=[r for r in C if (r['T'],r['law'],r['method'])==k];assert len(x)==48
  for r in x:near(val(r,'gain')+val(r,'regret'),val(r,'delta')*val(r,'T')/8,1e-6)
  ans.append(dict(study='cycle',group=k[1],method=k[2],length=k[0],tapes=len(x),gain=av(x,'gain'),regret=av(x,'regret'),ms=av(x,'sec')*1000))
 f=io.StringIO();w=csv.DictWriter(f,fieldnames=list(ans[0])+['predicted','se','first','repeat','regret'],lineterminator='\n');w.writeheader()
 for r in ans:w.writerow({k:format(x,'.10g')if isinstance(x,float)else x for k,x in r.items()})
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
