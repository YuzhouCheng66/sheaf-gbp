from aspenplay import *
import aspenget as src
def setsnew():
 rows=[r for r in csv.DictReader(open(O/'aspen-get0.csv'))if int(r['retained'])>=16]
 return [[r for r in rows if r['task']in src.jobs],sorted([r for r in rows if r['task']not in src.jobs],key=lambda r:r['task'])]
def getpanel(group,j):
 if not group:
  t,X,d=restorew(j);return 'wild',t,X,d
 r=setsnew()[group-1][j];t=r['task'];p=src.dest/(t+'.parquet')
 assert src.digest(p)==r['sha']
 N,dup,x=src.read(p);assert len(x)==int(r['retained'])
 g=sets(12)//4;d=(g[:,0]!=g[:,1]).astype(float)
 return 'nine'if group==1 else 'other'if int(r['binary'])else 'soft',t,x,d/d.sum()
def study(group,j):
 lab,t,X,d=getpanel(group,j)
 R,ref=reference(X,d);I=sets(12).astype(np.int32);N=len(X);H=min(1024,N//4);M=N-H
 rates,C=schedule(M);out=[];arm=np.empty(M,np.int32);y=np.empty(M)
 for law in ['iid','shuffle']:
  for tape in range([32,128,48][group]):
   seed=[8200000,15000000,17000000][group]+1000*j+tape
   rng=np.random.default_rng(seed)
   ix=rng.integers(0,N,N) if law=='iid'else rng.permutation(N)
   x=np.ascontiguousarray(X[ix]);u=rng.uniform(size=(N,3));hist=np.ascontiguousarray(x[H:]);U=u[H:]
   R0=R.mean(0);cost=R[ix[H:]]if law=='shuffle'else np.broadcast_to(R0,(M,len(d)))
   base=cost@d
   st=perf_counter();mu=scores2(x,d,H,u);fit=perf_counter()-st
   order=rng.permutation(16)
   for nm in ['raw','cap2','cap3','cap4','cap6','peel']:
    st=perf_counter();Q=np.ascontiguousarray(make(mu,d,nm));K=len(Q);q=Q[0]
    prep=perf_counter()-st
    err=max(abs(Q.mean(0)-d).max(),abs(Q@incidence(I)-1/6).max(),-Q.min())
    assert err<1e-8 and np.all(Q[:,d==0]==0)
    # tie priority independent of pilot and deployment
    prior=np.ascontiguousarray(order[order<K],dtype=np.int32)
    gaps=base[:,None]-cost@Q.T;pure=gaps[:,0].sum()/N
    baseinfo=dict(group=lab,task=t,draw=tape,stream=law,N=N,H=H,plan=nm,K=K,**ref,fit=fit,prep=prep,balance=err,pure=pure,best=gaps.sum(0).max()/N)
    def log(name,gain,sec,share=-1.,drift=''):
     out.append(dict(**baseinfo,method=name,gain=gain,risk=ref['base']-gain,sec=sec,share=share,drift=drift))
    modes=[(0,'moss')]
    if nm in ['cap2','cap3','raw']:modes.extend([(2,'quarter'),(6,'halfbonus'),(7,'warm'),(4,'commit'),(3,'greedy')])
    if nm=='cap2':modes.append((1,'symmetric_ucb'))
    if lab=='soft':modes.append((5,'no_coin'))
    for mode,name in modes:
     warm=max(1,M//(5*K))if mode==4 else 8
     sec=lib().play(hist,M,12,I,len(d),Q,K,U,prior,mode,warm,arm,y)
     assert sec>=0 and min(arm)>=0 and max(arm)<K and np.all((y>=0)&(y<=1))
     log(name,gaps[np.arange(M),arm].sum()/N,sec,(arm==0).mean())
    if nm=='peel':continue
    b=Q[1];a=1./K;v=q-b;delta=-4*(cost@v)
    phi=np.empty((M,2))
    for post in ([0,1]if nm in ['cap2','raw']else [1]):
     sec=lib().bell(hist,M,12,I,len(d),Q,U,rates,a,phi,y,post)
     assert sec>=0
     pred=phi[:,1]@np.arange(M-1,-1,-1)*delta[0]**2/(4*N)if law=='iid'else ''
     log('bell'if post else 'belllatent',(phi[:,0]-a)@delta/(4*N),sec,phi[:,0].mean(),pred)
    path=np.empty((M,5));c=min(.5,np.sqrt((1/a-1)/M))
    for mode,rate,name in [(0,c,'reciprocal'),(2,.1,'fixed')]:
     sec=call()(hist,M,12,I,len(d),np.ascontiguousarray(q),np.ascontiguousarray(b),U,a,mode,rate,0.,path)
     assert sec>=0
     log(name,(path[:,0]-a)@delta/(4*N),sec,path[:,0].mean())
    if nm in ('raw','cap2','cap3'):
     res=np.empty(12);aa=np.ascontiguousarray(base);bb=np.ascontiguousarray(cost@q)
     assert tests()(hist,M,12,I,len(d),d,q,U,aa,bb,res)>0
     for h,name in enumerate(['ucb','cons05','cons20','gate']):log(name,res[3*h]/N,res[3*h+2],res[3*h+1]/M)
 print(lab,j,t,len(out),'ok',flush=True)
 return out
if __name__=='__main__':
 i,n=map(int,sys.argv[1:3]);tag=sys.argv[3]
 jobs=[(0,j)for j in range(27)]if tag=='dev'else [(g,j)for g,L in enumerate(setsnew(),1) for j in range(len(L))]
 putrows(tag+str(i),[r for group,j in jobs[i::n]for r in study(group,j)])
