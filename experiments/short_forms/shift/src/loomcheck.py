"""Audit binary and ordinal tests, using only aggregate tables."""
from roomcheck import *
def data(t):return read('loom-'+t)
def queries(a):return list(map(int,a['queries'].split()))
def check_development():
 dev=data('dev');dtab=[]
 for m in 'star blend half weak plain learned'.split():
  parts={t:[a for a in dev if a['tag']==t and a['method']==m] for t in 'long short hex tal mg'.split()}
  assert [len(u)for u in parts.values()]==[64,64,111,361,64]
  loss={t:mean(z,'loss')for t,z in parts.items()}
  dtab.append(dict(method=m,**loss,equal=st.mean(loss.values())))
 assert min(dtab[:4],key=lambda x:x['equal'])['method']=='half'
 save('loom-devavg',dtab)
def main():
 if '--core' not in sys.argv:check_development()
 ps=data('panel');assert len(ps)==65
 C={int(z['rep']):set(map(int,z['candidates'].split()))for z in ps}
 assert set(C)==set(range(65)) and all(len(a)==80 and all(sum(x//10==j for x in a)==5 for j in range(16))for a in C.values())
 plan=data('plan');assert len(plan)==64*14
 F={(int(z['rep']),z['method']):queries(z)for z in plan}
 assert len(F)==len(plan) and all(len(set(A))==len(A)==40 and set(A)<=C[i] for (i,m),A in F.items())
 base='equal corr oas one dense irt adaptive style signed'.split()
 ablate='first random pool nocross full norisk tie learned'.split()
 matched=[m for m in base if m!='adaptive']+['ridge','logit','cat','tab']
 small='corr oas one dense first'.split()
 D={}
 L=sum([data(k)for k in ['score','irt','bifit','reg']],[])
 for a in data('tab'):
  assert a['targets']=='80'
  L.append(dict(a,task='bin',method='tab',policy='split',loss=a['brier'],fit_s=a['train_s'],prep_s=0.,design_s=0.,bytes='',single_s='',forms=1))
 for a in L:
  i,m,p,k,t=int(a['rep']),a['method'],a['policy'],int(a['k']),a['task'];q=queries(a)
  if m=='adaptive':assert not q and k==40 and 1<=int(a['forms'])<=128
  else:
   assert len(set(q))==len(q)==k and set(q)<=C[i]
   if t=='minus':assert max(q)<150
   if t=='bin' and (i,p)in F:assert q==F[i,p][:k]
  if t=='bin' and m not in ['tab','style','signed']:assert float(a['gap'])<1.e-7
  v=(i,t,m,p,k);assert v not in D
  D[v]=a
 assert len(D)==64*51
 rows=[];summary=[];used=set()
 def get(t,m,p,k):
  ids=[(i,t,m,p,k)for i in range(64)];used.update(ids)
  return [D[j]for j in ids]
 for fam,t,k,alg in [('equal40','bin',40,base),('short36','bin',36,base),('same','bin',40,matched),('ablation','bin',40,ablate),('minus','minus',38,small),('ord','ord',40,small),('same_extra','bin',40,ablate)]:
  A=get(t,'split','split',k)
  for m in ['split']+alg:
   pol='split' if fam.startswith('same') else m
   u=k if m=='split' else 40 if t=='bin'else k
   B=get(t,m,pol,u)
   med=lambda name:st.median(float(x[name])for x in B) if B[0][name]!=''else ''
   times=[sum(float(x[n])for n in ('fit_s','prep_s','design_s'))for x in B]
   summary.append(dict(family=fam,method=m,k=u,loss=mean(B,'loss'),error=mean(B,'error') if t!='ord'else '',offline_s=st.median(times),fit_s=med('fit_s'),plan_s=med('design_s'),prep_s=med('prep_s'),single_s=med('single_s'),batch_s=med('batch_s'),cache=med('bytes'),forms=mean(B,'forms')))
   if m!='split':
    d=[float(b['loss'])-float(a['loss']) for a,b in zip(A,B)]
    rows.append(dict(family=fam,m=len(alg),method=m,**pair(d,len(alg))))
 assert used==set(D)
 save('loom-summary',summary);save('loom-pairs',rows)
 for f in dict.fromkeys(r['family'] for r in rows):
  v=[r for r in rows if r['family']==f];print(f,len(v),'wins',sum(r['lo']>0 for r in v),'losses',sum(r['hi']<0 for r in v))
if __name__=='__main__':main()
