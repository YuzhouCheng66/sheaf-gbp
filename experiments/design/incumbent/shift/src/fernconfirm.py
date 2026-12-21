from ferninput import prep,targets
from fernscore import *
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier,HistGradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
def fit(x,y,k,seed,law):
 a=np.random.default_rng(910011+k*100+seed).permutation(len(x))[:13312]
 z=x[a];v=y[a[:4096]];lo,hi=np.percentile(z[:4096],[.5,99.5],axis=0)
 z=np.clip(z,lo,hi);z=(z-z[:4096].mean(0))/np.maximum(z[:4096].std(0),1.e-8)
 t=perf_counter();cols=[]
 for h in range(4 if law=='views'else 3):
  I=(np.arange(z.shape[1])%3!=h-1)if law=='views'else np.ones(z.shape[1],bool)
  for f in range(3 if law=='views'else 4):
   r=880000+10000*k+1000*seed+100*h+f
   ia=np.arange(4096)if law=='views'else np.random.default_rng(r).permutation(4096)[:2048+1024*h]
   model=[LogisticRegression(max_iter=300),ExtraTreesClassifier(n_estimators=48,min_samples_leaf=3,random_state=r,n_jobs=1),HistGradientBoostingClassifier(max_iter=60,max_leaf_nodes=15,random_state=r),KNeighborsClassifier(n_neighbors=19,algorithm='brute',n_jobs=1)][f]
   model.fit(z[ia][:,I],v[ia]);cols.append(model.predict_proba(z[4096:,I])[:,1])
 return np.stack(cols,axis=1),perf_counter()-t
def replay(x,law,u,mode):
 N=len(x);I=sets(12);M=len(I)
 prior=np.ones(M)/M
 if mode!='blind':prior=.7*meta(12,2,law)+.3*prior
 t=perf_counter();cand=prior;cnt=np.zeros(M);tot=np.zeros(M)
 bump=0;check=0.;viol=0.;maxgap=0.;L=[];rad=[];fits=0
 log=np.log(2*M*N/.05)
 for l in range(0,N,128):
  h=min(N,l+128)
  if mode!='ucb'and l in [512,1024,2048,4096,8192]:
   est=(tot+8*tot.sum()/l)/(cnt+8)
   f=max(.1,512/(l+512));cand=(1-f)*assign(-est)+f*prior;fits+=1
  p=cand
  if mode in ('guard','ucb'):
   r=np.sqrt(log/(2*np.maximum(1,cnt)));mu=tot/np.maximum(1,cnt)
   lo=np.maximum(0,mu-r);up=np.minimum(1,mu+r)
   width=(up-lo)/2
   opt=assign(-up);fits+=1
   if mode=='ucb' or opt@up-cand@lo>4*(cand@width):
    p=opt;bump+=h-l
   certificate=opt@up-p@lo
   viol=max(viol,certificate-4*p@width)
   check+=certificate*(h-l)
   rad.append((p@width)*(h-l))
  idx=np.searchsorted(np.r_[np.cumsum(p)[:-1],1.],u[l:h])
  a=x[np.arange(l,h)[:,None],I[idx]]
  np.add.at(cnt,idx,1.);np.add.at(tot,idx,(a[:,0]-a[:,1])**2)
  L.append((l,h,p))
 sec=perf_counter()-t
 value=sum((x[l:h,I].mean(2)-x[l:h].mean(1)[:,None]).__pow__(2).sum(0)@p for l,h,p in L)/N
 assert viol<1e-9 and cnt.sum()==N and all(abs(p@incidence(I)-2/12).max()<1e-9 and p.min()>=0 for _,_,p in L)
 return dict(mode=mode,risk=value,sec=sec,bump=bump/N,cert=check/N/4,rad=sum(rad)/N,viol=viol,fits=fits)
def run(j):
 k=j%6;seed=(j//6)%2;law='bags'if j>=12 else 'views'
 x,y,rec=prep(k)
 with open('results/shift/fern-input%d.csv'%k)as f:assert next(csv.DictReader(f))['sha']==rec['sha']
 v,dur=fit(x,y,k,seed,law);I=sets(12)
 assert 0<=v.min()and v.max()<=1
 N=len(v)
 risk=((v[:,I].mean(2)-v.mean(1)[:,None])**2).mean(0)
 opt=assign(risk)
 base=dict(task=targets[k],seed=seed,law=law,N=N,uniform=risk.mean(),meta=risk@meta(12,2,law),match=risk@opt,fitsec=dur)
 out=[]
 for draw in range(8):
  u=np.random.default_rng(998100+20*j+draw).uniform(size=N)
  for mode in ['adapt','blind','guard','ucb']:
   out.append(dict(**base,draw=draw,**replay(v,law,u,mode)))
 print(j,'OK',flush=True)
 return out
if __name__=='__main__':
 i,n=map(int,sys.argv[1:])
 put('fresh'+str(i),[r for j in range(i,24,n)for r in run(j)])
