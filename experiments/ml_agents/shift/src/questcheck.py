"""Read released aggregate tables, recompute the locked comparisons without raw labels."""
from roomcheck import *
def data(v):return read('quest-'+v)
def team(z):return board[int(z['idx'])]['agent_org'].strip().casefold() or '(blank)'
def model(z):return board[int(z['idx'])]['model_org'].strip().casefold() or '(blank)'
with open('shift/swe-board.csv')as f:board=list(csv.DictReader(f))
def tie_ranks(V):
 a=sorted(V);D=defaultdict(list)
 for k,v in enumerate(a):D[v].append(k)
 return [st.mean(D[v]) for v in V]
def rho(V):
 a,b=[tie_ranks([float(z[m]) for z in V]) for m in ('truth','pred')]
 return st.correlation(a,b)if st.pstdev(a)>0 and st.pstdev(b)>0 else ''
def unit(V,f,s):
 d=defaultdict(list)
 for v in V:d[s(v)].append(f(v))
 return {i:st.mean(t)for i,t in d.items()}
def idx(z):return (z['tag'],int(z['rep']))
def main():
 P={idx(z):z for z in data('panel')};F={idx(z):z for z in data('forecast')}
 S=data('scores');D={(idx(z),z['method']):z for z in S}
 assert len(P)==64 and len(F)==58 and len(S)==len(D)
 vs=defaultdict(list);out=[];pairs=[];sens=[]
 for z in data('agents'):vs[int(z['rep']),z['method']].append(z)
 own='orig oas dense pmf irt random fdense fpmf firt'.split()
 same='moas mdense mpmf mirt ridge group level mean logit cat'.split()
 fixed='main short free freeshort exact morig plain mplain shift'.split()
 ex={'llm':'drop scramble kron meanOAS balanced add'.split(),'swe':'medium mediumshift odds'.split()}
 for i,p in P.items():
  tag,b=i;names=own+same+fixed+ex[tag];k=32 if tag=='llm' else 64
  assert set(names)=={m for j,m in D if j==i}
  J={8*int(v)+u for v in p['candidates'].split() for u in range(8)}
  for m in names:
   z=D[i,m];a=list(map(int,z['queries'].split()))
   assert set(a)<=J and len(set(a))==len(a)==int(z['k'])==(0 if m=='mean'else k-8 if m in ('short','freeshort')else k)
   assert 0<=float(z['brier'])<=1 and float(z['gap'])<1.e-7 and int(z['bits'])<=len(a)
   if m in same+['morig','drop','scramble','kron','add','exact','meanOAS','mplain','shift','odds']and m!='mean':
    assert z['queries']==D[i,'main']['queries']
   if tag=='swe':
    val=vs[b,m];assert len(val)==len(set(v['idx'] for v in val))==int(p['m'])
    check(z['brier'],mean(val,'loss'));check(z['mae'],mean(val,'mae'))
  check(D[i,'main']['brier'],D[i,'exact']['brier'])
  if i in F:
   assert F[i]['queries']==D[i,'main']['queries'] and F[i]['free']==D[i,'free']['queries']
   for u in ('cache','bits'):check(F[i][u],D[i,'main'][u])
 assert {r['idx'] for r in vs[0,'main']}=={r['idx'] for b in range(1,6)for r in vs[b,'main']}
 assert len(vs[0,'main'])==sum(len(vs[b,'main'])for b in range(1,6))==109
 train={z['agent_org'].strip().casefold() or '(blank)' for z in board[:64]}
 for tag in ('llm','swe'):
  ll=tag=='llm';keys=sorted(i for i in F if i[0]==tag)
  names=own+same+fixed+ex[tag]
  def scores(m):return [D[i,m]for i in keys]
  def groups(m):
   if ll:return {b:float(D[(tag,b),m]['brier'])for _,b in keys}
   return unit(vs[0,m],lambda v:float(v['loss']),team)
  for m in names:
   L=scores(m);g=groups(m)
   def med(t):return st.median(float(z[t])for z in L) if L[0][t] else ''
   def macro(t):return mean(L,t) if ll else st.mean(unit(vs[0,m],lambda v:float(v[t]),team).values())
   def paid(t):
    H=[z for z in vs[0,m] if z[t]!='']
    return mean(H,t) if H else ''
   out.append(dict(tag=tag,method=m,k=med('k'),loss=st.mean(g.values()),mae=macro('mae'),unweighted=mean(L,'brier'),units=len(g),bits=mean(L,'bits'),cache=med('cache'),off_ms=1000*med('off'),single_us=1.e6*med('single'),batch32_us=1.e6*med('batch'),rank=L[0]['rank']if not ll else '',pick=mean(L,'pick')if ll else '',paid=''if ll else sum(q['cost']!='' for q in vs[0,m]),cost=''if ll else paid('cost'),api=''if ll else paid('api'),full=''if ll else paid('full')))
   if not ll:
    v=vs[0,m]
    for desc,U,label,target in [('future',v,team,'loss'),('model_org',v,model,'loss'),('other_repo',v,team,'outside'),('other_org',[q for q in v if team(q)not in train],team,'loss'),('rolling',sum([vs[j,m]for j in range(1,6)],[]),team,'loss'),('random',vs[6,m],team,'loss')]:
     means=unit(U,lambda z:float(z[target]),label)
     sens.append(dict(setting=desc,method=m,n=len(U),units=len(means),loss=st.mean(means.values()),equal_rows=mean(U,target),mae=mean(U,'mae')if target=='loss'else '',bias=mean(U,'pred')-mean(U,'truth')if target=='loss'else '',rank=rho(U)if target=='loss'else ''))
  def family(nm,l,controls,count=0):
   a=groups(l)
   for r in controls:
    u=groups(r)
    assert set(u)==set(a)
    vals=[u[k]-a[k]for k in a]
    pairs.append(dict(tag=tag,family=nm,method=l,other=r,m=count or len(controls),**pair(vals,count or len(controls))))
  family('mechanism','main',['drop','scramble','morig']if ll else ['morig'],4)
  family('own','main',own);family('short','short',own);family('free','free',own)
  family('same','main',same);family('specific','main',['add','kron','balanced']if ll else ['medium','mediumshift','odds'])
  family('supplement','main',['mplain','plain','shift','free','short']+(['meanOAS'] if ll else []))
  family('free_short','freeshort',own)
 save('quest-summary',out);save('quest-pairs',pairs);save('quest-sensitivity',sens)
 for t,g in dict.fromkeys((z['tag'],z['family'])for z in pairs):
  V=[z for z in pairs if z['tag']==t and z['family']==g]
  print(t,g,len(V),sum(z['lo']>0 for z in V),sum(z['hi']<0 for z in V))
 print('max error',max(float(z['gap'])for z in S))
if __name__=='__main__':main()
