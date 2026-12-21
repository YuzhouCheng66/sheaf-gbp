"""Repeat-fit contrasts, prospective risk extrapolations and tail sensitivity."""
from loomcheck import *
from loombounds import coefficient,lower,stratified_lower
def crossed_alt(d,sr,sc,si,B,m,k):
 c=coefficient(B,.025,k)
 if not math.isfinite(c):return -1.
 R=math.sqrt(1+B*c*c/(B-1));u=d-c*sr;w=abs(d)+c*sr;s=sc+c*si
 if (u-math.sqrt(m-1)*s)/R<-.5:return -1.
 T=m*u/R-((m-1)*s*s+m*w*w)/(R*R)
 return R*math.expm1((T+math.log(.025))/m)
def main():
 L=data('risk');D={(int(a['rep']),a['method'],a['policy']):a for a in L}
 assert len(D)==len(L)==1024
 for a in L:
  check(float(a['J'])+float(a['V']),a['R'])
  check(float(a['R'])-float(D[int(a['rep']),'split',a['policy']]['R']),a['delta'])
  assert float(a['W'])>=0
 result=[];ex=[]
 get=lambda m,p:[D[i,m,p]for i in range(64)]
 for p in ['own','fixed']:
  A=get('split',p)
  for m in 'oas first full dense pool one corr'.split():
   B=get(m,p)
   d=lambda t:[float(b[t])-float(a[t])for a,b in zip(A,B)]
   for t in ['R','J','V']:
    result.append(dict(policy=p,method=m,part=t,change=mean(B,'change'),main_change=mean(A,'change'),**pair(d(t),8)))
   if p=='own':
    for n in [128,256]:
     pred=[x+64*y/n for x,y in zip(d('J'),d('V'))];observed=d('R'+str(n))
     ex.append(dict(method=m,n=n,pred=st.mean(pred),obs=st.mean(observed),**pair([x-y for x,y in zip(observed,pred)],14)))
 save('loom-mechanism',result);save('loom-extrapolate',ex)
 S=get('oas','own');d,w=mean(S,'delta'),mean(S,'W')
 z,=data('cross');assert (z['B'],z['m'])==('107','4033')
 args=[float(z[t])for t in ['delta','sr','sc','si']]+[107,4033]
 check(args[0],float(z['other'])-float(z['ours']))
 A=[]
 for a in [.05,.025]:
  for k in [3,5,6,7,9,10,20]:
   for h in [1,2,4]:
    l,c=stratified_lower(d,w,64,4,a,k,h)
    A.append(dict(design='strata',error=a,kr=k,kc='',hetero=h,delta=d,lower=l))
   for kc in [k,50,100,500,800]:
    c=coefficient(107,a/2,k);g=coefficient(4033,a/2,kc)
    l=args[0]-c*args[1]-g*(args[2]+c*args[3])
    if kc==k:check(l,lower(*args,a/2,a/2,k)[0])
    A.append(dict(design='cross',error=a,kr=k,kc=kc,hetero='',delta=args[0],lower=l))
   if a==.05:A.append(dict(design='sensitivity',error=a,kr=k,kc='none',hetero='',delta=args[0],lower=crossed_alt(*args,k)))
 save('loom-endpoints',A)
 print('risk',len(result),len(ex),len(A))
if __name__=='__main__':main()
