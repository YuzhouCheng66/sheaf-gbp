"""Compare the locked, familywise predictions and every prespecified baseline."""
from grainforecast import *
def main():
 panel={key(z):z for z in data('panel')};F={key(z):z for z in data('train')}
 V=data('score');M={(key(z),z['method']):z for z in V}
 D={(z['tag'],z['mode'],z['term']):z for z in data('forecast')}
 W={z['rep']:z for z in data('overlap')}
 common='c r u split direct nullc nullr oasc oasr'.split()
 own='first oas dense pool pmf irt adaptive'.split()
 same='nullr oasr ridge pmfsame irtsame total'.split()
 required=set(common+own+same)
 assert len(V)==len(M) and set(M)=={(i,j) for i,z in panel.items()for j in (required if z['mode']=='main'else common)}
 for (i,m),z in M.items():
  assert z['mode']==F[i]['mode']and z['rep']==F[i]['rep'] and int(z['k'])==80
  assert 0<=float(z['brier'])<=1 and 0<=float(z['mae'])<=1 and float(z['gap'])<1.e-7
  assert all(float(z[k])>=0 for k in ['offline_s','batch_s','single_s','cache','prompt_bytes'])
  if m not in own:
   assert z['queries']==F[i]['queries'];check(z['prompt_bytes'],F[i]['prompt'])
  elif m!='adaptive':
   q=z['queries'].split();assert len(set(q))==len(q)==8 and set(q)<=set(panel[i]['candidates'].split())
  if m=='direct':check(z['brier'],M[i,'split']['brier'])
  if z['mode']=='main':
   a=W[z['rep']];assert a['train_old']==panel[i]['old_train'] and a['test_old']==panel[i]['old_test']
   if m in common and int(a['test_new']):assert 0<=float(z['new_brier'])<=1
 def val(i,m,t='brier'):return float(M[i,m][t])
 comparisons=[];predictions=[];summary=[];rates=[]
 for t,h in sorted({(z['tag'],z['mode']) for z in F.values()}):
  A=[i for i,z in F.items()if i[0]==t and z['mode']==h]
  base=dict(tag=t,mode=h,blocks=len(A));assert len(A)>1
  def compare(m,k='brier',n=4):return pair([val(i,m,k)-val(i,'r',k)for i in A],n)
  terms=[compare(m)for m in ['c','u']]
  for y,m,x in zip(['gain','extra'],['c','u'],terms):
   p=D[t,h,y]
   f=lambda v:float(p[v])
   predictions.append(dict(**base,term=y,pre=f('delta'),pre_lo=f('lo'),pre_hi=f('hi'),forecast=p['joint'],test=decision(terms),single=decision(terms[:1]),
    inside=int(f('lo')<=x['delta']<=f('hi')),**x))
  for m in sorted(required if h=='main'else common):
   q=[M[i,m]for i in A]
   new=[i for i in A if M[i,m]['new_brier']]
   size=lambda i:int(W[F[i]['rep']]['test_new'])
   total=sum(size(i)for i in new)
   summary.append(dict(**base,method=m,**{k:mean(q,k) for k in ['brier','mae','error','bits','prompt_bytes','cache','rounds']},**{k:st.median(float(z[k])for z in q)for k in ['offline_s','single_s','batch_s']},n_new=total,new_brier=sum(size(i)*val(i,m,'new_brier')for i in new)/total if total else ''))
  if h=='main':
   for label,models in [('same',same),('own',own)]:
    for k in ['brier','mae']:
     for m in models:comparisons.append(dict(**base,group=label,metric=k,other=m,**compare(m,k,len(models))))
  for cost in [0.,.0005,.001,.002]:
   actual=[val(i,'c')-val(i,'r')>cost for i in A]
   for method in ['c','r','loo','gate','oracle']:
    def choice(i,j):
     z=F[i]
     return {'c':False,'r':True,'loo':float(z['gap'])>cost,'gate':min(float(z['gain']),float(z['extra']))>cost,'oracle':actual[j]}[method]
    act=[choice(i,j)for j,i in enumerate(A)]
    v=[val(i,'r')+cost if a else val(i,'c') for i,a in zip(A,act)]
    rates.append(dict(**base,cost=cost,method=method,raw=sum(act),needed=sum(actual),tp=sum(x and y for x,y in zip(actual,act)),loss=st.mean(v),gate_s=st.median(float(F[i]['gate_s'])for i in A),loo_s=st.median(float(F[i]['loo_s'])for i in A)))
 for k,L in [('pairs',comparisons),('predictions',predictions),('summary',summary),('rates',rates)]:save('grain-'+k,L)
 print('verified',len(M),'models',len(predictions),'predictions',len(comparisons),'comparisons')
if __name__=='__main__':main()
