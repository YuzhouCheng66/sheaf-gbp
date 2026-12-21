"""WinoGrande and two-task diagnostics. Aggregates only."""
from loomcheck import *
def main():
 L=data('lm');blocks=data('models')
 D={(int(a['rep']),a['method']):a for a in L}
 assert len(D)==len(L)==544 and len(blocks)==32
 core='first oas dense pmf irt adaptive ridge'.split();extra='short pool swap pmfct pmfsame irtsame random offset mean'.split()
 for i,z in enumerate(blocks):
  C=set(map(int,z['candidates'].split()))
  assert int(z['rep'])==i and len(C)==16
  for m in ['split']+core+extra:
   a=D[i,m];q=queries(a);k=int(a['k'])
   assert float(a['gap'])<1.e-7 and k==(70 if m=='short'else 0 if m=='mean'else 80)
   if m!='adaptive':assert len(q)==len(set(q))==k//10 and set(q)<=C
   else:assert int(a['rounds'])==80 and q==[]
   if m in ['pmfsame','irtsame','ridge']:assert q==queries(D[i,'split'])
 def summ(V,avg,med):
  return {**{k:mean(V,k)for k in avg.split()},**{k:st.median(float(z[k])for z in V)for k in med.split()}}
 sm=[];pairs=[]
 for m in ['split']+core+extra:
  V=[D[i,m]for i in range(32)]
  sm.append(dict(method=m,**summ(V,'k brier mae error prompt_bytes rounds forms','single_s batch_s offline_s cache')))
  if m=='split':B=V;continue
  for g in ['brier','mae']:
   u=7 if m in core else 9
   pairs.append(dict(m=u,method=m,metric=g,**pair([float(x[g])-float(y[g])for x,y in zip(V,B)],u)))
 save('loom-lmsummary',sm);save('loom-lmpairs',pairs)
 if '--core' in sys.argv:return
 Z=data('mix');Q={(z['tag'],int(z['rep']),z['method']):z for z in Z}
 assert len(Q)==len(Z)==1248
 mg={int(z['rep']):z for z in data('dev')if z['tag']=='mg'and z['method']=='half'}
 sm=[];pairs=[]
 for t,n in [('mg',64),('lm',32)]:
  for m in 'split pmfsame global first oas regression calibrated water net counts half cv axis'.split():
   V=[Q[t,i,m] for i in range(n)]
   for i,z in enumerate(V):
    assert z['queries']==Q[t,i,'split']['queries']
    check(sum(float(z['d'+str(j)]) for j in range(5)),z['unclipped'])
    if m=='split':check(z['brier'],mg[i]['loss'] if t=='mg'else D[i,m]['brier'])
    if m=='pmfsame' and t=='lm':check(z['brier'],D[i,m]['brier'])
    if m=='global':check(z['d0'],Q[t,i,'split']['d0'])
    if m=='water':check(z['mae'],Q[t,i,'split']['mae'])
   sm.append(dict(tag=t,method=m,**summ(V,'brier mae unclipped weight w0 w1 w2 w3 w4 d0 d1 d2 d3 d4','single_s batch_s base_s extra_s cv_s')))
   for ref in ['global','axis']:
    if m==ref:continue
    for g in ['brier','mae']:
     u=4 if ref=='global' and m in ['split','pmfsame']and g=='brier'else 48
     pairs.append(dict(tag=t,base=ref,m=u,method=m,metric=g,**pair([float(z[g])-float(Q[t,i,ref][g]) for i,z in enumerate(V)],u)))
 save('loom-mixsummary',sm);save('loom-mixpairs',pairs)
 print('language',len(D),'diagnostics',len(Q))
if __name__=='__main__':main()
