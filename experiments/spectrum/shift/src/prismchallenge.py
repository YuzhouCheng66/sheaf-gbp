"""Secondary comparisons after the first readout. No dependence on unreleased arrays."""
from prismsum import *
def main():
 # Free cell selection versus balanced marginal prediction
 sc=table('strong');assert len(sc)==1140
 U={int(z['rep']):float(z['loss'])for z in table('scores')if z['tag']=='llm'and z['method']=='focus'}
 assert len(U)==57
 S=[]
 for j in ['pmf','irt','dense','block','joint']:
  for n in [8,16,24,32]:
   r=[z for z in sc if z['method']==j and int(z['calls'])==n]
   assert len(r)==57 and set(int(z['rep'])for z in r)==set(U)
   for z in r:assert len(set(z['cells'].split()))==n
   for m in ['loss','group']:
    # Paired descriptive stress test, 2 estimands x 5 methods per budget.
    x=dict(method=j,budget=n,metric=m,focus24=st.mean(U.values()),risk=mean(r,m),**{k:st.median(float(z[k])for z in r)for k in ['params','fitms','single']},adjust=10,**pair([float(z[m])-U[int(z['rep'])]for z in r],10))
    S.append(x)
    if n==24:print('free',j,m,*[round(x[k],7)for k in ['risk','lo','hi']])
 put('strongpairs',S)
 # Gate comparators recover both previously computed parents, row by row.
 D=table('gate')
 L={(z['tag'],z['rep'],z['fold'],z['task'],z['method']):z['loss'] for z in table('field')if z['method'] in ('gaussian','binary')}
 assert len(D)==4957
 for z in D:
  for m in ['gaussian','binary']:check(z[m],L[z['tag'],z['rep'],z['fold'],z['task'],m])
  check(float(z['gaussian'])+float(z['H'])-2*float(z['C']),z['binary'])
  z['method']='stats'
 W=groups(D,'method',['stats'],'gaussian binary mix gate C H a switch'.split());tests=[]
 for t in ['llm','tau']:
  v=lambda j:W[t,'stats',j]
  for m in ['mix','gate']:
   for b in ['gaussian','binary']:
    diff=[v(b)[i]-x for i,x in v(m).items()]
    tests.append(dict(tag=t,method=m,control=b,left=meanf(v(m)),right=meanf(v(b)),C=meanf(v('C')),H=meanf(v('H')),ratio=meanf(v('C'))/meanf(v('H')),scale=meanf(v('a')),switch=meanf(v('switch')),adjust=4,**pair(diff,4)))
 put('gatepairs',tests)
 # One fixed role across all 70 tasks, one draw per task.
 g=table('gains');g=[z for z in g if z['tag']=='tau']
 a=defaultdict(list)
 for z in g:a[int(z['fold']),z['contrast']].append(z)
 scores=defaultdict(dict)
 for z in table('scores'):
  if z['tag']=='tau'and z['method']in ['train','bal','trainfixed','balfixed']:scores[int(z['fold']),z['method']][key(z)]=float(z['loss'])
 rows=[]
 for (j,k),r in sorted(a.items()):
  assert len(r)==len(set(map(key,r)))==70
  v=mean(r,'delta');q=pair([float(z['blind'])for z in r],1)
  flip=lambda s:int((s>0)!=(v>0))
  h,c='',''
  if k=='B_even':
   h=meanf(scores[j,'bal'])-meanf(scores[j,'train'])
   c=meanf(scores[j,'balfixed'])-meanf(scores[j,'trainfixed'])
  rows.append(dict(fold=j,contrast=k,exact=v,history=mean(r,'pre'),one=q['delta'],lo=q['lo'],hi=q['hi'],blinderror=flip(q['delta']),preerror=flip(mean(r,'pre')),refit=h,clip=c,fliprefit=flip(h)if h!=''else '',flipclip=flip(c)if c!=''else ''))
 assert len(rows)==350;put('singleroles',rows)
 for k in ['A_shared','B_even','D_half']:
  r=[z for z in rows if z['contrast']==k]
  print(k,'roles',[(s,sum(z[s]for z in r))for s in ['blinderror','preerror','fliprefit','flipclip']if r[0][s]!=''], 'exclude0',sum(z['lo']>0 or z['hi']<0 for z in r))
def probes():
 tests=[];D=table('probe');F=table('oracle')
 assert len(D)==148710 and len(F)==1335
 for h in [.1,.25,.5,.75,.95]:
  V=groups([z for z in D if float(z['eps'])==h],'method','gauss full cubic quad structured prior'.split(),['loss','raw'])
  for t in ['llm','tau']:
   U=[z for z in F if z['tag']==t and float(z['eps'])==h]
   for m in ['cubic','full','structured','quad','prior']:
    x=V[t,m,'loss'];y=V[t,'gauss','loss']
    w=dict(tag=t,eps=h,method=m,loss=meanf(x),gaussian=meanf(y),adjust=15 if m not in ['quad','prior']else 1,oracle_rel=mean(U,'gauss')/mean(U,'mean'),cubic_rel=mean(U,'cubic')/mean(U,'gauss'))
    w.update(pair([y[j]-x[j]for j in x],w['adjust']));tests.append(w)
    if m=='cubic':print(t,h,*[round(w[k],8)for k in ['oracle_rel','cubic_rel','gaussian','delta','lo','hi']])
 put('probepairs',tests)
if __name__=='__main__':main();probes()
