"""HPC-only complete public response panels. No model or score."""
import pyreadstat,csv,numpy as np
from collections import Counter
from pathlib import Path
P=Path('private/pulse');R=Path('results/shift')
rows=[]
def panels(tag,groups,key,dom):
 X=[];Z=[];masks=[]
 for b,(site,level,Y,nc) in enumerate(groups):
  rng=np.random.default_rng((931541 if tag=='st'else 941549)+b)
  mask=np.zeros(len(dom),bool)
  if tag=='st':
   U=np.array([rng.permutation(3)+j*3 for j in range(5)])
   mask[U[:,0]]=True;mask[rng.permutation(U[:,1])[:3]]=True
  else:mask[rng.permutation(10)[:6]]=True
  X.append(Y[:-128]);Z.append(Y[-128:]);masks.append(mask)
  rows.append([tag,b,site,level,len(X[-1]),128,nc,' '.join(map(str,np.flatnonzero(mask)))])
 assert len(groups)>=15
 for label,value in [('train',X),('test',Z)]:
  with (P/(tag+'-'+label+'.npz')).open('xb')as f:np.savez(f,data=np.array(value,dtype='u1'),mask=masks,key=key,dom=dom)
 print(tag,len(groups),len(set(s[0]for s in groups)),flush=True)
def school():
 facets='PER356 RES13478 SEL58 STR2345678 EMO3568 OPT18 ASS5 SOC48 ENE3467 CUR6 CRE378 TOL6 EMP8 TRU5 COO4'.split()
 cols=['STA_'+s[:3]+str(j).zfill(2)for s in facets for j in range(1,9)]
 key=[-1 if str(j)in s[3:]else 1 for s in facets for j in range(1,9)]
 ids=['SiteID','CohortID','SchID','StdID']
 x,_=pyreadstat.read_sav(str(P/'st.sav'),usecols=cols+ids)
 x=x[x[cols].isin([1,2,3,4,5]).all(axis=1)].dropna(subset=ids)
 x=x.drop_duplicates(ids,keep=False)
 print('complete unique',len(x),'neg',key.count(-1),flush=True)
 r=np.random.default_rng(731411);groups=[]
 for (site,level),v in x.groupby(ids[:2]):
  blocks=[];part=[];nc=0
  for sch in r.permutation(sorted(v.SchID.unique())):
   X=v[v.SchID==sch][cols].to_numpy()
   part.extend(r.permutation(X)[:16-len(part)]);nc+=1
   if len(part)==16:blocks.extend(part);part=[]
   if len(blocks)==192:
    groups.append((site,level,np.array(blocks)>3,nc));blocks=[];nc=0
    if sum(1 for a,d,_,_ in groups if (site,level)==(a,d))==4:break
 panels('st',groups,key,np.repeat(np.arange(5),3))
def eng():
 langs='Finnish Turkish German Russian Hungarian Polish Dutch Spanish Swedish French Portuguese Norwegian Italian Danish Czech Romanian Greek Estonian Japanese Indonesian Serbian Bulgarian Korean Slovak Croatian Lithuanian'.split()
 table={s:[]for s in langs};ids=Counter()
 with (P/'eng.csv').open(encoding='latin1')as f:
  r=csv.reader(f);h=next(r)
  ix=[h.index('q%d_%d'%(j,k))for j in [19,20,21,22,24,25,26,27,29,30]for k in range(1,5)]
  for z in r:
   i=z[1];ids[i]+=1;l=z[6]
   if not i or i in ('NULL','NA')or l not in table or l!=z[28] or z[16]!='0'or z[25]!='0':continue
   if all(z[j]in ('0','1')for j in ix):table[l].append((i,bytes(int(z[j])for j in ix)))
 r=np.random.default_rng(731413);groups=[]
 for l in langs:
  a=[v for i,v in table[l]if ids[i]==1]
  N=min(3,len(a)//384)
  if N:
   Y=np.frombuffer(b''.join(a),'u1').reshape(-1,40)
   for X in r.permutation(Y)[:384*N].reshape(N,384,40):groups.append((l,'',X,''))
 key=[1 if j==i else -1 for i in [1,4,2,1,4,4,1,2,3,2] for j in range(1,5)]
 panels('en',groups,key,np.zeros(10,int))
school();eng()
with (R/'pulse-panel.csv').open('x')as f:
 w=csv.writer(f);w.writerow('tag rep site cohort n m schools candidates'.split());w.writerows(rows)
