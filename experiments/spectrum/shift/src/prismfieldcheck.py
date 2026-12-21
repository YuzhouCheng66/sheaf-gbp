"""Audit stage two and produce paired estimates without counting roles as replicates."""
from prismsum import *
def main():
 names='gaussian binary witness random greedy cubic empirical structured 2pl logistic'.split()
 V=groups(table('field'),'method',names,['loss','raw'])
 R=table('timing'); assert len(R)==12960
 assert len({(z['tag'],z['rep'],z['fold'],z['slot'],z['method'])for z in R})==len(R)
 print('max gap', max(float(z['gap'])for z in R))
 assert all(float(z['gap'])<1.e-8 for z in R)
 comp='binary/gaussian witness/gaussian witness/random greedy/witness greedy/gaussian greedy/cubic'.split()
 stats=[];tests=[]
 for t in ['llm','tau']:
  for j in names:
   a=[z for z in R if z['tag']==t and z['method']==j]
   assert len(a)==(456 if t=='llm'else 840)
   item=dict(tag=t,method=j,units=len(V[t,j,'loss']),loss=meanf(V[t,j,'loss']),raw=meanf(V[t,j,'raw']),model=mean(a,'modelrisk'),**{k:st.median(float(z[k])for z in a)if a[0][k]!=''else '' for k in 'terms params single fitms'.split()})
   stats.append(item);print(t,j,*[round(v,8) if v!=''else '-' for v in list(item.values())[3:]])
  for k in comp:
   l,r=k.split('/');x,y=V[t,l,'loss'],V[t,r,'loss']
   row=dict(tag=t,method=l,control=r,left=meanf(x),right=meanf(y),adjust=6,**pair([y[j]-x[j]for j in x],6))
   tests.append(row);print(t,k,*[round(row[s],8)for s in 'delta lo hi win'.split()])
 put('fieldsumm',stats);put('fieldpairs',tests)
if __name__=='__main__':main()
