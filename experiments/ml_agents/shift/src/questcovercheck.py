"""Cross-check subsets, selected and oracle comparisons. No raw responses."""
from roomcheck import *
import itertools
def main():
 P={int(z['rep']):z for z in read('quest-panel')if z['tag']=='llm'}
 W={(int(z['rep']),z['method'],int(z['k'])):z for z in read('quest-second')}
 V=defaultdict(list);tab=[];det=[]
 for z in read('quest-cover'):V[int(z['block']),int(z['rep']),z['policy'],int(z['k'])].append(z)
 assert len(V)==57*2*5
 for block in (1,2):
  for b in range(57):
   c=list(map(int,P[b]['candidates'].split()))
   for k in (24,32):
    sub=V[block,b,'subset',k]
    assert [z['queries'] for z in sub]==[' '.join(str(8*g+i)for g in q for i in range(8))for q in itertools.combinations(c,k//8)]
    best=max(sub,key=lambda z:float(z['gain']))
    if block==2:check(sub[0]['count'],W[b,'three'if k==24 else 'four',k]['brier'])
    for n in (16,24,32):
     p,=V[block,b,'spread',n]
     if block==2:
      for m in ['count','level']:check(p[m],W[b,m,n]['brier'])
     for m in ['count','level','corr','intercept']:
      x=float(p[m]);v=[float(z[m])for z in sub]
      det.append(dict(block=block,rep=b,method=m,k=n,other=k,loss=x,avg=st.mean(v),selected=float(best[m]),oracle=min(v),share=sum(t>x for t in v)/len(v),trace=best['queries']))
  for m in ['count','level','corr','intercept']:
   for n in (16,24,32):
    for k in (24,32):
     a=[z for z in det if z['block']==block and z['method']==m and z['k']==n and z['other']==k]
     assert len(a)==57
     for r in ['avg','selected','oracle']:
      tab.append(dict(block=block,method=m,k=n,other=k,against=r,loss=mean(a,'loss'),control=mean(a,r),share=mean(a,'share'),**pair([z[r]-z['loss'] for z in a],18)))
    if m!='count':
     a=[z for z in det if z['block']==block and z['k']==n and z['other']==32]
     x=[z['loss']for z in a if z['method']=='count'];v=[z['loss']for z in a if z['method']==m]
     tab.append(dict(block=block,method='count',k=n,other=n,against=m,loss=st.mean(x),control=st.mean(v),share='',**pair([t-u for t,u in zip(v,x)],9)))
 save('quest-coversubject',det);save('quest-coverpairs',tab)
 for z in tab:
  if z['method']=='count' and z['k']==24:
   print(z['block'],z['other'],z['against'],*[round(z[k],6)for k in ['loss','control','lo','hi']],z['win'],round(z['share'] or 0,3))
if __name__=='__main__':main()
