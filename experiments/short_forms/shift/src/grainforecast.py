"""Familywise pre-score predictions from the two tasks."""
from roomcheck import *
def data(t):return read('grain-'+t)
def key(z):return z['tag'],int(z['idx'])
def decision(d):
 if all(z['lo']>.001 for z in d):return 'raw'
 if any(z['hi']<.001 for z in d):return 'below'
 return 'uncertain'
def main():
 P={key(z):z for z in data('panel')};D=data('train')
 assert len(P)==len(D)==len(data('panel')) and set(P)==set(map(key,D))
 for z in D:
  p=P[key(z)];Q=z['queries'].split()
  assert len(Q)==len(set(Q))==8 and set(Q)<=set(p['candidates'].split())
  for k in ('mode','rep'):assert p[k]==z[k]
  assert float(z['prompt'])>0 and int(z['gate'])==(min(float(z['gain']),float(z['extra']))>.001)
  assert int(z['loo'])==(float(z['gap'])>.001)
  check(z['uncentered'],float(z['align'])-float(z['observed'])+float(z['clip']))
 out=[]
 for t,u in sorted(set((v['tag'],v['mode'])for v in D)):
  H=[v for v in D if (v['tag'],v['mode'])==(t,u)]
  assert len(H)>=1
  if len(H)==1:continue
  x=[pair([float(z[k])for z in H],4) for k in ['gain','extra']]
  for k,d in zip(['gain','extra'],x):out.append(dict(tag=t,mode=u,blocks=len(H),term=k,gate=mean(H,'gate'),loo=mean(H,'loo'),joint=decision(x),alone=decision(x[:1]),**d))
  print(t,u,len(H),decision(x),[[round(1000*y[v],3)for v in ('delta','lo','hi')] for y in x])
 save('grain-forecast',out)
if __name__=='__main__':main()
