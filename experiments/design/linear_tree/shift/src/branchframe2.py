from branchbase import put,sys
from branchspectral import *
sh,n=map(int,sys.argv[1:])
def rnd(e,U,rng,F):
 q=U@np.linalg.qr(rng.normal(size=(U.shape[1],min(U.shape[1],e.cap))))[0]
 if not e.children:F[:,e.idx]=q[:,0]*np.sqrt(e.mass[0])
 for c in e.children:rnd(c,q,rng,F)
def simulate(e,tau,l,rng):
 d=len(l);m=len(tau)
 info,x=fit(e.mass,l);x=np.pad(x,(0,d-len(x)))
 t=perf_counter()
 F=np.empty((d,m))
 realize(e,np.diag(np.sqrt(x))[:,:len(e.mass)],F)
 info['construct']=perf_counter()-t
 info['defect']=np.linalg.norm(F@F.T-np.diag(x))
 assert info['defect']<1e-7 and max(abs((F*F).sum(0)-tau))<1e-7
 P=np.diag(1/l);R=F.copy()
 rnd(e,np.eye(d),rng,R)
 info['random']=sum(l)-np.trace(np.linalg.inv(P+R@R.T))
 for _ in range(4):dominate(e,d,rng)
 N=2048
 Y=rng.normal(size=(d,N))*np.sqrt(l[:,None])
 X=rng.normal(size=(m,d,N))+np.sqrt(tau[:,None,None])*Y
 _,h,_=encode(e,F,X,True)
 href=F@np.einsum('dm,mds->ms',F/np.sqrt(tau),X)
 info['msg']=np.max(abs(h-href));assert info['msg']<1e-6
 gain=np.cumsum(l**2*x/(1+l*x))
 pred=h*l[:,None]/(1+l*x)[:,None];g=np.cumsum((2*Y-pred)*pred,axis=0)
 info['mc']=g[-1].mean();info['se']=g[-1].std()/np.sqrt(N)
 info['z']=np.max(abs(g.mean(1)-gain)*np.sqrt(N)/g.std(1))
 return info
rows=[];graphs=[]
for case in range(sh,270,n):
 seed=case//27;d=[4,8,12][case%3];m=[8,16,32][case//3%3];decay=[0,.12,.6][case//9%3]
 rng=np.random.default_rng(723451+case)
 l=np.exp(-decay*np.arange(d));tau=rng.lognormal(0,1,m)*[.08,1,12][seed%3]
 leaves=[Node(1,idx=i,tau=u)for i,u in enumerate(tau)]
 a=[Node(int(rng.integers(1,4)),leaves[i:i+4])for i in range(0,m,4)]
 b=[Node(int(rng.integers(1,6)),a[i:i+2])for i in range(0,len(a),2)]
 e=Node(d,b)
 rows.append(dict(case=case,d=d,m=m,decay=decay,**simulate(e,tau,l,rng)))
for case in range(sh,120,n):
 rng=np.random.default_rng(7292+case);tau=rng.lognormal(0,1,12);l=np.exp(-[0,.12,.6][case%3]*np.arange(4))
 leaves=[Node(1,idx=i,tau=u)for i,u in enumerate(tau)]
 sort=np.argsort(-tau)
 groups=[[]for _ in range(4)]
 for i in sort:min((g for g in groups if len(g)<3),key=lambda g:sum(tau[j]for j in g)).append(i)
 for name,gr in [('greedy',groups),('random',np.arange(12).reshape(4,3)),('cluster',sort.reshape(4,3))]:
  e=Node(4,[Node(1,[leaves[i]for i in g])for g in gr])
  graphs.append(dict(case=case,method=name,**simulate(e,tau,l,rng)))
put('frame'+str(sh),rows);put('group'+str(sh),graphs)
