"""Exploratory low-rank and adaptive controls. Matched on nominal queries."""
from grainforecast import *
def main():
 O={(key(z),z['method']):z for z in data('score')if z['mode']=='main'}
 L=data('stress');D={(key(z),z['method']):z for z in L}
 methods=['raw','slope8','slope10','slope16','train8','train10','train16','pmfsame','pmfcal','fisher']
 assert set(D)=={(i,m) for i,q in O for m in methods} and len(L)==len(D)
 for (i,m),z in D.items():
  if m in ('raw','pmfsame'):
   u=O[i,'r' if m=='raw'else m]
   for k in ('brier','mae','cache','prompt_bytes'):check(z[k],u[k])
  if m.startswith(('train','slope')):
   r=int(m[5:]);assert int(z['cache'])==8*(240*r+160) and float(z['tail'])>=0.
  assert all(0<=float(z[k])<=1 for k in ['brier','mae'])
  assert all(float(z[k])>0 for k in ['off_s','single_s','batch_s','prompt_bytes'])
 out=[];pairs=[]
 for t in ('arc','gsm8k'):
  ids=sorted({i for i,m in D if i[0]==t})
  for m in methods:
   V=[D[i,m]for i in ids]
   out.append(dict(tag=t,method=m,**{v:mean(V,v)for v in 'brier mae cache prompt_bytes tail'.split()},**{v:st.median(float(z[v])for z in V)for v in ['off_s','single_s','batch_s']}))
  for a,b in [('raw','fisher'),('raw','pmfcal'),('raw','train8'),('raw','slope8'),('train8','pmfsame'),('slope8','pmfsame'),('train8','pmfcal'),('slope8','pmfcal')]:
   pairs.append(dict(tag=t,focus=a,other=b,**pair([float(D[i,b]['brier'])-float(D[i,a]['brier'])for i in ids],8)))
 save('grain-cost',out);save('grain-costpairs',pairs)
 print('stress',len(L))
if __name__=='__main__':main()
