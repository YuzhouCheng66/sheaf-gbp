"""Subject-paired analyses on reserved slots from the published scores."""
from roomcheck import *
def main():
 readq=lambda s:read('quest-'+s)
 panels={int(z['rep']):z for z in readq('panel')if z['tag']=='llm'}
 R={int(z['rep']):z for z in readq('reserve')}
 seq=list(range(57))
 assert sorted(panels)==sorted(R)==seq
 L=readq('second')
 K={(int(z['rep']),z['method'],int(z['k'])):z for z in L}
 names='count greedy dense_equiv level ridge levelpool ridgepool pmf irt rasch pmffree irtfree synfree densefree'.split()
 extras='original sync dense oas emp equal common random three entropy shuffle'.split()
 jobs=[(m,k)for k in range(8,33,8)for m in names]+[(m,24)for m in extras]+[('emp_rate',0),('four',32),('levelfour',32)]
 assert len(L)==len(K)==len(jobs)*57
 tab=[];pairs=[];moments=[]
 for b in seq:
  u=R[b];p=panels[b]
  assert u['subject']==p['label']and u['original']==p['form']
  assert len(set((u['original']+' '+u['reserved']).split()))==16
  can=list(map(int,p['candidates'].split()))
  for m,k in jobs:
   a=K[b,m,k];q=list(map(int,a['queries'].split()))
   assert len(q)==len(set(q))==k and all(v//8 in can for v in q)
   assert len({v//8 for v in q})==int(a['models'])
   assert float(a['gap'])<1.e-7 and 0<=int(a['bits'])<=k
   assert all(0<=float(a[t])<=1 for t in ('brier','shrink','mae','alpha'))
   if m in 'count dense_equiv level ridge levelpool ridgepool pmf irt rasch original sync dense oas emp equal shuffle'.split():
    assert q==[8*g+((j+i)%8)for j,g in enumerate(can)for i in range(k//8)]
   if m in ('four','levelfour'):assert q==[8*g+i for g in can[:4]for i in range(8)]
   if m=='count':
    for t in ['brier','shrink','mae']:check(a[t],K[b,'dense_equiv',k][t])
  a=K[b,'count',24];j=dict(rep=b,subject=p['label'])
  for s in '12':
   v,u,e=[float(a[t+s]) for t in 'zue']
   j.update({'v'+s:v,'u'+s:u,'e'+s:e,'ratio'+s:u/e,'predict'+s:int(v>0 and 12*u>e>0)})
  for n,m,h in [('count','four','count'),('level','levelfour','level')]:
   j['delta_'+n]=float(K[b,m,32]['brier'])-float(K[b,h,24]['brier'])
  moments.append(j)
 for m,k in jobs:
  x=[K[b,m,k]for b in seq]
  med=lambda t:st.median(float(y[t])for y in x)
  tab.append(dict(method=m,k=k,loss=mean(x,'brier'),shrink=mean(x,'shrink'),mae=mean(x,'mae'),models=mean(x,'models'),bits=mean(x,'bits'),cache=med('cache'),off_ms=med('off')*1e3,single_us=med('single')*1e6,batch32_us=med('batch')*1e6))
 def select(m,k,field='brier'):return [float(K[b,m,k][field])for b in seq]
 def contrast(label,l,r,m,x,y):
  vals=[v-u for u,v in zip(x,y)]
  pairs.append(dict(family=label,method=l,other=r,m=m,**pair(vals,m)))
 def family(label,l,k,controls):
  for j,n in controls:contrast(label,l+str(k),j+str(n),len(controls),select(l,k),select(j,n))
 def fixed(items,k=24):return [(m,k)for m in items.split()]
 family('primary','count',24,fixed('level ridge'))
 family('allocation','count',24,fixed('greedy common random three')+[('count',32)])
 family('attrib','count',24,fixed('original sync oas emp dense levelpool ridgepool equal'))
 family('bench','count',24,fixed('level ridge pmf irt pmffree irtfree densefree synfree greedy',32))
 family('extra','count',24,fixed('shuffle entropy rasch pmf irt pmffree irtfree synfree densefree')+[('emp_rate',0)])
 family('budget32','count',32,fixed('level ridge pmf irt pmffree irtfree synfree densefree greedy',32))
 for l,r in [('count','four'),('level','levelfour')]:
  contrast('coverage',l+'24',r+'32',2,select(l,24),select(r,32))
 shrink=[m for m,k in jobs if k==24]
 for m in shrink:
  contrast('offset',m+'24shrunk',m+'24',len(shrink),select(m,24,'shrink'),select(m,24))
  if m!='count':contrast('shrunk','count24shrunk',m+'24shrunk',len(shrink)-1,select('count',24,'shrink'),select(m,24,'shrink'))
 old={(int(a['rep']),a['method']):float(a['brier']) for a in readq('scores')if a['tag']=='llm'}
 for m,r in [('freeshort','balanced'),('freeshort','free'),('free','balanced'),('balanced','main')]:
  contrast('first',m,r,4,[old[b,m]for b in seq],[old[b,r]for b in seq])
 for v in '12':
  print('signal',v,sum(j['predict'+v] for j in moments),*[round(st.median(j[k+v]for j in moments),6)for k in ['v','u','e','ratio']])
 print('worst matrix gap',max(float(j['gap'])for j in L),'pairs',len(pairs))
 save('quest-secondsummary',tab);save('quest-secondpairs',pairs);save('quest-moments',moments)
if __name__=='__main__':main()
