from whisperpop import *
sh,n=map(int,sys.argv[1:]);rows=[];checks=[];spec=[]
for idx,L in enumerate([0,.001,.005,.01,.025,.05,.075,.10,.125,.25,.5,1.,2.,4.,8.]):
 if idx%n!=sh:continue
 ref=oracle(L) if L else np.repeat(8.,4)
 for g,groups in enumerate([[4],[3,1],[2,2],[2,1,1],[1,1,1,1]]):
  tick=time.perf_counter()
  best=None
  for a in [1.,.6,.75,.9,1.1,1.25,1.4,1.55,1.7]:
   t=a*np.sqrt(1+L);table=local(L,t,121)
   gain1,dig,pred=design(L,t,121,table,groups)
   score0=np.min(gain1/ref)
   if a==1.:default=score0
   if best is None or score0>best[0]:best=score0,t,table,gain1,dig,pred
  val,t,table,G,dig,pred=best
  p,x=laws(L,t,301,table,groups)
  G2=gain(p,x,pred)
  rows.append(dict(lam=L,g=g,r=len(groups),t=t,ratio=min(G2/ref),fitratio=val,default=default,sec=time.perf_counter()-tick,err=max(abs(G2-G)/ref),**{'k%d'%(i+1):G2[i]/ref[i]for i in range(4)}))
  if L in [.01,.025,.05,.25]:
   rng=np.random.default_rng(93826+idx);m=16384
   vals=[]
   for b in range(12):
    Y=rng.normal(size=(m,len(groups)))*np.sqrt(L)
    X=Y[:,None]+rng.normal(size=(m,8,len(groups)))
    pr=deploy(X,t,table,groups,pred)
    z=X.mean(1)*L/(L+.125)
    vals.append(np.sum((2*z-pr)*pr,axis=2))
   v=np.column_stack(vals)/ref[:,None]
   for i in range(4):
    checks.append(dict(lam=L,g=g,k=i+1,mean=v[i].mean(),se=v[i].std()/np.sqrt(v.shape[1]),exact=G2[i]/ref[i]))
   spec.append(dict(lam=L,g=g,groups=' '.join(map(str,groups)),t=t,pair=''.join(map(str,table)),digits=''.join(map(str,dig.ravel())),dec=' '.join(map(str,pred.ravel()))))
put('pop'+str(sh),rows);put('check'+str(sh),checks);put('table'+str(sh),spec)
