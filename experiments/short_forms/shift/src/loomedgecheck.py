"""Recheck transfers, predictions and the two-count receiver from aggregate tables."""
from loomcheck import *
def main():
 L=data('edge');D={(a['tag'],int(a['lang']),int(a['rep']),int(a['n'])):a for a in L}
 assert len(L)==len(D)==1144
 base={(a['tag'],int(a['lang']),int(a['rep'])):a['loss'] for a in data('dev')if a['method']=='half'}
 base.update({('lm',0,int(a['rep'])):a['brier']for a in data('lm')if a['method']=='split'})
 nest={(int(a['rep']),a['method']):a for a in data('nest')if a['n']=='64'}
 base.update({('pf',0,i):nest[i,'a0']['base']for i in range(64)})
 assert len(base)==760
 for (*idx,n),a in D.items():
  if n==64:
   check(a['base'],base[tuple(idx)]);check(a['base'],a['a0']);check(a['cv'],a['a'+a['j']])
   if idx[0]=='pf':
    for j in range(6):check(nest[idx[2],'a'+str(j)]['same'],a['a'+str(j)])
  else:assert a['cv']=='' and idx[0]in ('long','short')
  r=float(a['r']);u=min(max(0.,float(a['a'])),r)
  w=u/max(1e-15,u+(r-u)*48/n)
  check(a['weight'],w);check(a['forecast'],w*u)
 S=[];Q=[]
 for t in 'long short hex tal mg lm pf'.split():
  for n in ([64,128,256,1024]if t in ('long','short')else [64]):
   V=[D[(*i,n)]for i in base if i[0]==t]
   p=mean(V,'forecast');a=mean(V,'actual')
   med=lambda k:st.median(float(z[k])for z in V)
   S.append(dict(tag=t,n=n,blocks=len(V),base=mean(V,'base'),exact=mean(V,'cv')if n==64 else '',tangent=mean(V,'tangent'),forecast=p,actual=a,rel=abs(a-p)/p,weight=mean(V,'weight'),**{k:med(k) for k in 'fit_s extra_s valid_s grid_s base_single tan_single base_cache tan_cache'.split()}))
   for m in ['tangent']+(['cv']if n==64 else []):
    num=6 if m=='cv'and t!='pf'else 14
    Q.append(dict(tag=t,n=n,method=m,m=num,**pair([float(z['base'])-float(z[m])for z in V],num)))
 save('loom-edgesummary',S);save('loom-edgepairs',Q)
 L=data('counts');D={(a['tag'],int(a['rep']),a['method']):a for a in L}
 assert len(L)==len(D)==384
 S=[];Q=[]
 for t,n in [('mg',64),('lm',32)]:
  for m in ['counts','split','ridge_count','ridge_raw']:
   V=[D[t,i,m]for i in range(n)]
   for i,z in enumerate(V):
    assert float(z['gap'])<1.e-8 and int(z['inputs'])==(80 if m=='ridge_raw'else 16)
    if m=='split':check(z['brier'],base[t,0,i])
   if m=='counts':B=V
   else:Q.append(dict(tag=t,method=m,**pair([float(x['brier'])-float(y['brier']) for x,y in zip(V,B)],6)))
   S.append(dict(tag=t,method=m,brier=mean(V,'brier'),weight=mean(V,'t'),**{k:st.median(float(x[k])for x in V)for k in 'inputs cache fit_s fold_s extra_s single_s batch_s'.split()}))
 save('loom-countsummary',S);save('loom-countpairs',Q)
 print('verified',len(base),'panels and',len(D),'count comparisons')
if __name__=='__main__':main()
