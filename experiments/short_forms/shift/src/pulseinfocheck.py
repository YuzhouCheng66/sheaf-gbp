"""Partial identification and development comparisons, separate from locked families."""
from pulsecheck import *
def main():
 V=data('info');H={key(z):z for z in data('diff')}
 assert len(V)==len(H)==209 and {key(z)for z in V}==set(H)
 for z in V:
  w=H[key(z)];d=float(z['actual'])
  check(d,w['uncentered']);check(float(z['c'])+d,w['gain']);check(float(z['u'])+d,w['extra'])
  check(min(float(z[k]) for k in ('u','c')),z['a'])
  assert d-1.e-9<=float(z['lower'])<=float(z['upper'])+1.e-9<=float(z['first'])+2.e-9
  if z['tag']=='en':
   check(z['var'],w['tax'])
   assert float(z['lower'])-1.e-9<=float(z['exact'])<=float(z['upper'])+1.e-9
   for suf,j in [('','a'),('c','c')]:
    target=.001-float(z[j])
    kind=z['status'+suf]
    if kind=='impossible':assert target>float(z['exact']) and not z['kl'+suf]
    elif kind=='free':assert target<=float(z['pi'])+1.e-12 and float(z['kl'+suf])==0.
    else:assert kind in ('finite','limit')and float(z['pi'])<=target<=float(z['exact'])+1.e-12 and 0<float(z['kl'+suf])<=math.log(27)+1.e-10
 L=[]
 for t,n in SPEC:
  A=[z for z in V if z['tag']==t and int(z['n'])==n]
  for suf,j in [('','a'),('c','c')]:
   def num(k,ineq,nonzero=False):return sum(ineq(float(z[k])+float(z[j]))and (not nonzero or bool(int(z['nonzero']))) for z in A)
   fail=lambda x:x<.001-1.e-10
   ok=lambda x:x>.001+1.e-10
   pos=[float(z['kl'+suf])for z in A if z['kl'+suf] and float(z['kl'+suf])>0]
   L.append(dict(tag=t,n=n,reference=j,blocks=len(A),nonzero=sum(int(z['nonzero'])for z in A),actual=num('actual',ok),
    initial=num('first',fail),ruled_out=num('upper',fail),nontrivial=num('upper',fail,True),possible=num('lower',ok),
    exact_out=num('exact',fail)if t=='en'else '',free=sum(z['status'+suf]=='free'for z in A)if t=='en'else '',
    pos_kl=len(pos)if t=='en'else '',median_nats=st.median(pos)if pos else '',
    **{k:avg(A,k)+avg(A,j) if A[0][k]else '' for k in ['first','upper','lower','exact','pi']}))
 save('pulse-bounds',L)
 if '--core' in sys.argv:return
 old=data('old');B={(z['tag'],z['rep'],z['method']):z for z in read('loom-counts')}
 assert set((z['tag'],z['rep'])for z in old)==set(k[:2]for k in B)and len(old)*4==len(B)
 for z in old:
  for k,q in [('split','split'),('c','ridge_count'),('r','ridge_raw')]:check(z[k],B[z['tag'],z['rep'],q]['brier'])
  check(float(z['c'])-float(z['r']),z['gain']);check(float(z['u'])-float(z['r']),z['extra'])
  assert int(z['gate'])==(min(float(z['pred']),float(z['extra_pred']))>.001)
 out=[]
 for t in ('mg','lm'):
  A=[z for z in old if z['tag']==t]
  def cost(z,m):
   if m=='oracle':return min(cost(z,j)for j in ('c','r'))
   if m in ('gate','loo'):return cost(z,'r' if int(z[m])else 'c')
   return float(z[m])+.001*(m=='r')
  for m in ['c','r','u','split','gate','loo','oracle']:
   out.append(dict(tag=t,method=m,blocks=len(A),raw=sum(int(z['gate'])for z in A),needed=sum(float(z['gain'])>.001 for z in A),tp=sum(int(z['gate'])and float(z['gain'])>.001 for z in A),
    pred=mean(A,'pred'),actual=mean(A,'gain'),actual_u=mean(A,'extra'),tax_ratio=mean(A,'observed')/mean(A,'tax'),cost=st.mean(cost(z,m) for z in A),**pair([cost(z,m)-cost(z,'gate')for z in A],1)))
 save('pulse-dev',out)
 print('bound tables',len(L),'development batches',len(old))
if __name__=='__main__':main()
