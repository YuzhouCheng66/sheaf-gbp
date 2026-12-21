"""Verify training freeze and evaluate the five boundary and four transfer comparisons."""
from roomcheck import *
import itertools
def main():
 R=lambda s:read('quest-'+s)
 panels={int(z['rep']):list(map(int,z['candidates'].split()))for z in R('panel')if z['tag']=='llm'}
 for a,b in zip(R('reserve'),R('third'),strict=True):
  assert (a['subject'],a['original'])==(b['subject'],b['original'])
  assert len(set((a['original']+' '+a['reserved']+' '+b['reserved']).split()))==24
 plan=R('boundplan');out=R('bound');detail=R('boundother')
 assert len(plan)==len(out)==4560 and len(detail)==399
 V=defaultdict(list);U={}
 for a,b in zip(plan,out,strict=True):
  assert all(a[k]==b[k]for k in ['rep','queries','k','policy'])
  check(a['gain'],b['gain'])
  assert all(0<=float(b[m])<=1 for m in ['count','corr','intercept','level'])
  V[int(b['rep']),int(b['k'])].append(dict(a,**b))
 for z in detail:U[int(z['rep']),z['method']]=z
 pairs=[];tab=[]
 for b in range(57):
  C=panels[b]
  for k in (32,56):
   assert [z['queries']for z in V[b,k]]==[' '.join(str(8*g+i)for g in q for i in range(8))for q in itertools.combinations(C,k//8)]
  for k in (16,24):
   z,=V[b,k]
   assert z['queries']==' '.join(str(8*g+(j+i)%8)for j,g in enumerate(C)for i in range(k//8))
  vals=V[b,16][0];v,u,e=[float(vals[t])for t in 'vue'];assert min(v,u,e)>0
  r=dict(rep=b,ratio=u/e,high=int(u/e>2.5))
  small=V[b,24][0];x=V[b,32];best=max(x,key=lambda z:float(z['gain']))
  r.update(dict(spread24=float(small['count']),avg32=mean(x,'count'),chosen32=float(best['count']),level=float(small['level']),corr=float(small['corr'])))
  for m in 'ridge aug augpool original pmf pmffree24 pmffree32'.split():
   q=U[b,m];J=list(map(int,q['queries'].split()))
   assert len(J)==len(set(J))==int(q['k'])==(32 if m.endswith('32') else 24) and all(i//8 in C for i in J)
   if 'free'not in m:assert q['queries']==small['queries']
   r[m]=float(q['brier'])
  a=V[b,16][0];y=V[b,56];tr=(float(a['gain'])-mean(y,'gain'))/56
  r.update(dict(trace=tr,trace_pref=int(tr>0)))
  for label in ['count','raw_intercept','raw_count','level']:
   l=float(a[label]);w=mean(y,label)
   r[label+'_16']=l;r[label+'_56']=w;r[label+'_gap']=w-l
   r[label+'_choice']=l if r['high']else w
   r[label+'_trace']=l if tr>0 else w
  tab.append(r)
 def add(label,m,a,b,n):
  assert len(a)==len(b)
  pairs.append(dict(family=label,name=m,n=len(a),adjust=n,focus=st.mean(a),control=st.mean(b),**pair([y-x for x,y in zip(a,b)],n)))
 for m in ['count','raw_intercept','raw_count','level']:
  lo=[z for z in tab if not z['high']];hi=[z for z in tab if z['high']]
  for k,sub in [('high',hi),('low',lo)]:
   add(m,k,[z[m+'_16']for z in sub],[z[m+'_56']for z in sub],5)
  x=[z[m+'_gap']for z in lo];y=[z[m+'_gap']for z in hi]
  d=st.mean(y)-st.mean(x)
  margin=crit(min(len(x),len(y))-1,5)*math.sqrt(st.variance(x)/len(x)+st.variance(y)/len(y))
  pairs.append(dict(family=m,name='high_minus_low',n=57,adjust=5,focus=st.mean(x),control=st.mean(y),delta=d,lo=d-margin,hi=d+margin,win='',tie='',med='',loo_min='',loo_max=''))
  for k in ('16','56'):
   add(m,'rule_v_'+k,[z[m+'_choice']for z in tab],[z[m+'_'+k]for z in tab],5)
   add(m+'_trace','trace_v_'+k,[z[m+'_trace']for z in tab],[z[m+'_'+k]for z in tab],2)
 for family,names in [('transfer','avg32 chosen32 level corr'),('controls','ridge aug augpool original pmf pmffree24 pmffree32')]:
  for m in names.split():add(family,m,[z['spread24']for z in tab],[z[m]for z in tab],len(names.split()))
 save('quest-boundsubjects',tab);save('quest-boundpairs',pairs)
 print('rule hi, trace hi, sign matches',sum(z['high']for z in tab),sum(z['trace_pref']for z in tab),sum(z['high']==(z['count_gap']>0)for z in tab),sum(z['trace_pref']==(z['count_gap']>0)for z in tab))
 for z in pairs:
  if z['family']not in ['level','level_trace','raw_count','raw_count_trace','raw_intercept_trace']:
   print(z['family'],z['name'],z['n'],*[round(z[k],7)for k in 'focus control delta lo hi'.split()],z['win'])
if __name__=='__main__':main()
