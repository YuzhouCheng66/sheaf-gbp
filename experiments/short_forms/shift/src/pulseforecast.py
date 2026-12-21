"""Training-only signed forecasts and consistency of original and repaired logs."""
from roomcheck import *
def data(t):return read('pulse-'+t)
def key(z):return z['tag'],int(z['rep']),int(z['n'])
def panels():return {(z['tag'],int(z['rep'])):z for z in data('panel')}
def levels(V):
 S=panels();return sorted({S[key(z)[:2]]['site']for z in V})
def group(V,f):
 S=panels();return [st.mean(f(z)for z in V if S[key(z)[:2]]['site']==s)for s in levels(V)]
def avg(V,t):return st.mean(group(V,lambda z:float(z[t])))
def contrast(V,a,b=None,m=1):
 return pair(group(V,lambda z:float(z[a])-(float(z[b])if b else 0.)),m)
def main():
 O={key(z):z for z in data('plan')};S=panels()
 D={key(z):z for z in data('frozen')}
 assert set(D)==set(O) and len(D)==209 and len(S)==141
 for i,z in D.items():
  for k in 'queries bits raw c r gate loo'.split():assert O[i][k]==z[k]
  for k in 'gain extra loo_gap tax'.split():check(z[k],O[i][k])
  A=z['queries'].split()
  assert len(set(A))==len(A)==(4 if i[0]=='st'else 3)and set(A)<=set(S[i[:2]]['candidates'].split())
  assert int(z['gate'])==(min(float(z['gain']),float(z['extra']))>.001)
  assert float(z['gap'])<1.e-8 and float(z['tax'])>=0.
 L=[]
 for t,n in [('st',64),('en',64),('en',256)]:
  V=[v for i,v in D.items()if i[0]==t and i[2]==n]
  L.append(dict(tag=t,n=n,blocks=len(V),sites=len(levels(V)),gate=avg(V,'gate'),full=sum(int(z['gate'])for z in V),loo=avg(V,'loo'),bits=avg(V,'bits'),raw=avg(V,'raw'),quad=avg(V,'observed'),tax=avg(V,'tax'),extra=avg(V,'extra'),**contrast(V,'gain')))
 save('pulse-forecast',L)
 print('training forecasts',len(D))
if __name__=='__main__':main()
