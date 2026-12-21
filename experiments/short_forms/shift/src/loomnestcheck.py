"""Nested ablations and paired allocation. Aggregate data only."""
from loomcheck import *
def main():
 L=data('nest');D={(int(a['rep']),int(a['n']),a['method']):a for a in L}
 assert len(D)==len(L)==1472
 for (i,n,m),a in D.items():
  assert float(a['gap'])<1e-9 and 0<float(a['cap'])<=1
  check(float(a['own'])-float(a['base']),float(a['plan'])+float(a['read']))
  if m=='a0':check(a['base'],a['same']);check(a['own'],a['same'])
  if n==64:
   for v in ('first','oas','pool','dense','a0'):
    b=D[i,n,v];assert b['base']==a['base']
 for a in data('score'):
  if a['task']=='bin'and a['k']=='40'and a['method']in ['split','first','oas','pool','dense']:
   m=a['method'];r=D[int(a['rep']),64,'a0'if m=='split'else m]
   check(r['own' if a['policy']==m else 'same'],a['loss'])
 S=[];P=[]
 for n in [64,128,256]:
  for m in ['a'+str(i) for i in range(6)]+['cv']+('scramble first oas pool dense'.split()if n==64 else []):
   B=[D[i,n,'a0']for i in range(64)]
   for p in ['own','same']:
    V=[D[i,n,m if m!='cv'else 'a'+r[p+'_j']]for i,r in enumerate(B)]
    d=[float(z[p])-float(z['base']) for z in V]
    t=[float(z['fit_s'])+(float(z['cv_s']) if m=='cv'else 0.)for z in V]
    S.append(dict(n=n,method=m,policy=p,loss=mean(V,p),base=mean(V,'base'),fit_s=st.median(t),plus_s=st.median(float(z['augment_s'])for z in V),cv_s=st.median(float(z['cv_s'])for z in V),cap=mean(V,'cap'),step=mean(V,'step'),**pair(d,6 if m in ['a5','cv']and p=='same' else 52)))
    if p=='own' and n==64 and not m.startswith('a'):
     P.append(dict(method=m,**{k:mean(V,k)for k in 'base own same cross read plan changed'.split()}))
 save('loom-nestsummary',S);save('loom-alloc',P)
 print(len(S),len(P))
if __name__=='__main__':main()
