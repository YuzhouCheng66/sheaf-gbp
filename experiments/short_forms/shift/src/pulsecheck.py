"""Recompute the complete locked comparisons from anonymized per-panel rows."""
from pulseforecast import *
OWN='first oas corr dense pmf 2pl sdt pool'.split()
SAME='nullc nullr oasc oasr logit cat tab ref'.split()
BASE='c r u metric gate loo u0 split short'.split()
ADDITIONAL='equal nocross random'.split()
SPEC=[('st',64),('en',64),('en',256)]
def main():
 S=panels();F={key(z):z for z in data('frozen')}
 fm={(z['tag'],int(z['n'])):z for z in data('forecast')}
 V=data('diff');D={key(z):z for z in V}
 assert set(F)==set(D) and len(D)==len(V)==209
 M={};E={}
 def add(z,extra=False):
  i=key(z);s=S[i[:2]];j=(z['method'],z['policy']);q=z['queries'].split()
  assert len(set(q))==len(q)==int(z['k'])==(4 if i[0]=='st'else 3)-(j[0]=='short')
  assert set(q)<=set(s['candidates'].split()) and 0<=float(z['brier'])<=1
  if j[1]=='same' or j[0]=='split':assert z['queries']==F[i]['queries']
  if j[0]=='short':assert q==F[i]['queries'].split()[:-1]
  for t in ('fit_s','batch_s','single_s','cache','bits'):
   if z.get(t):assert float(z[t])>=0
  T=E if extra else M
  assert (i,*j) not in T;T[i,*j]=z
 for z in data('sc')+data('expert'):add(z)
 for m in ['tab','ref']:
  rows=data(m);assert len(rows)==141 and sum(int(z['targets']) for z in rows)==5176
  for z in rows:
   i=key(z);assert int(z['targets'])==(56 if i[0]=='st'else 16)and 0<=int(z['flat'])<=int(z['targets'])
   add(dict(**z,method=m,policy='same',k=len(z['queries'].split()),bits=F[i]['raw']))
 for z in data('extra'):
  assert float(z['match'])<1.e-8
  add(z,True)
 def ref(m):return 'own' if m in ('split','short')else 'same'
 def val(i,m,t='brier',pol=None,T=M):
  r=T[i,m,pol or ref(m)]
  return float(r[t])
 bas={(m,ref(m)) for m in BASE}
 control={(m,p)for m in OWN+ADDITIONAL for p in ('own','same')}|{(m,'same') for m in SAME}
 ext={(m,p)for m in 'nodom full pool first nocross dense oas direct split'.split() for p in ('own','same')}
 assert set(M)=={(i,*j)for i in F for j in (bas|control if i[2]==64 else bas)}
 assert set(E)=={(i,*j)for i in F if i[2]==64 for j in ext}
 for i,z in D.items():
  for t in ['gate','loo','bits','raw']:check(z[t],F[i][t])
  check(z['pred'],F[i]['gain'])
  for m,t in [('c','gain'),('u','extra'),('u0','uncentered')]:check(val(i,m)-val(i,'r'),z[t])
  check(z['uncentered'],float(z['align'])-float(z['observed'])+float(z['clip']))
  for m in ['gate','loo']:
   for t in ['brier','cache','bits']:check(val(i,m,t),val(i,'r' if int(z[m])else 'c',t))
  for m in BASE:
   if m!='short':check(val(i,m,'bits'),z['raw' if m=='r'else 'bits'] if m not in ('gate','loo')else z['raw' if int(z[m])else 'bits'])
  if i[2]==64:
   for m,p in ext:
    if m=='direct' and p=='own' and int(E[i,m,p]['tied']):continue
    if m in ['direct','split'] or m=='nodom' and i[0]=='en':check(val(i,m,pol=p,T=E),val(i,'split'))
    elif m!='full' and m!='nodom':check(val(i,m,pol=p,T=E),val(i,m,pol=p))
 out=[];pairs=[];senses=[];pred=[];prices=[]
 for tag,n in SPEC:
  A=[z for i,z in D.items() if (i[0],i[2])==(tag,n)]
  base=dict(tag=tag,n=n,blocks=len(A),clusters=len(levels(A)))
  def grouped(fn):return group(A,lambda z:fn(key(z)))
  def paired(l,r,pol,fam,m,T=M):
   v=grouped(lambda i:val(i,r,pol=pol,T=T)-val(i,l))
   pairs.append(dict(**base,family=fam,focus=l,control=r,policy=pol,m=m,**pair(v,m)))
  def summary(T,m,p,kind):
   V=[T[key(z),m,p]for z in A]
   def stat(t):return avg(V,t) if V[0].get(t)else ''
   def mid(t):return st.median(float(v[t]) for v in V)if V[0].get(t)else ''
   out.append(dict(**base,source=kind,method=m,policy=p,**{t:stat(t)for t in 'brier k bits cache pos neg mae err'.split()},
     **{t:mid(t)for t in ['fit_s','single_s','batch_s']},flat=sum(int(z['flat']) for z in V)if 'flat'in V[0]else ''))
  for m,p in sorted(bas|(control if n==64 else set())):summary(M,m,p,'locked')
  if n==64:
   for m,p in sorted(ext):
    summary(E,m,p,'post')
    paired('split',m,p,'post',len(ext),E)
   for l in ['gate','split','short']:
    for r in OWN:paired(l,r,'own','selection',8)
    if l!='short':
     for r in SAME:paired(l,r,'same','fixed',8)
   for l,r in [('c','nullc'),('c','oasc'),('r','nullr'),('r','oasr')]:paired(l,r,'same','prior',4)
   for r in OWN+ADDITIONAL:paired('split',r,'same','readout',len(OWN+ADDITIONAL))
  for l,r in [('c','r'),('u','r'),('u0','r'),('c','u'),('c','metric'),('split','c'),('split','r')]:paired(l,r,'same','mechanism',7)
  def price(i,m,rate):
   if m=='oracle':return min(price(i,u,rate) for u in ('c','r'))
   surcharge=float(m=='r' or m in ['gate','loo'] and int(D[i][m]))*.001 if rate=='packet' else (val(i,m,'bits')*.0001 if rate=='bit' else 0.)
   return val(i,m)+surcharge
  for rate in ['packet','bit','zero']:
   for m in ['c','r','gate','split','loo','oracle']:
    a=grouped(lambda i:price(i,m,rate));b=grouped(lambda i:price(i,'gate',rate))
    v=[x-y for x,y in zip(a,b)]
    primary=int(rate=='packet' and m in ['c','r']and n==64)
    prices.append(dict(**base,rate=rate,method=m,loss=st.mean(a),primary=primary,**pair(v,4 if primary else 1)))
  W=fm[tag,n]
  for t in 'gain extra uncentered align observed tax clip single perfect'.split():senses.append(dict(**base,term=t,**contrast(A,t)))
  B=lambda z:float(z['gain'])>.001
  P=lambda z:int(z['gate'])==1
  pred.append(dict(**base,raw=sum(map(P,A)),needed=sum(map(B,A)),both=sum(min(float(z['gain']),float(z['extra']))>.001 for z in A),
   tp=sum(P(z) and B(z)for z in A),fp=sum(P(z)and not B(z)for z in A),fn=sum(B(z)and not P(z)for z in A),
   ratio=avg(A,'observed')/avg(A,'tax'),actual=avg(A,'gain'),predicted=W['delta'],forecast_lo=W['lo'],forecast_hi=W['hi'],inside=int(float(W['lo'])<=avg(A,'gain')<=float(W['hi'])),mae=st.mean(group(A,lambda z:abs(float(z['gain'])-float(z['pred']))))))
 assert sum(z['primary'] for z in prices)==4
 for k,L in [('summary',out),('pairs',pairs),('utility',prices),('terms',senses),('predictions',pred)]:save('pulse-'+k,L)
 print('models',len(M),'attribution',len(E),'families',len(pairs),'passed primary',sum(z['primary']and z['lo']>0 for z in prices))
if __name__=='__main__':main()
