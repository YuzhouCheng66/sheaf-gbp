from lyrespeed import *
def greedy(m,p,mu,rich=False):
 n=2**m
 if rich:
  assert m==3
  C=((np.arange(2,256,2)[None,:]>>np.arange(n)[:,None])&1)
 else:
  C=np.column_stack([(np.arange(n)>>(m-k))==i for k in range(1,m+1)for i in range(2**k)])
 # weighted projection on previously selected features, including intercept
 Q=np.ones((n,1));w=np.sqrt(p)[:,None];seq=[];fits=[];F=[];G=[]
 for k in range(1,m+1):
  pref=np.arange(n)>>(m-k)
  mass=np.bincount(pref,weights=p)
  tot=np.zeros((len(mass),mu.shape[1]));np.add.at(tot,pref,mu*p[:,None])
  G.append(np.sum(tot**2/np.maximum(1e-30,mass[:,None])))
  R=C-Q@np.linalg.lstsq(w*Q,w*C,rcond=1e-11)[0]
  norm=(p@np.square(R))
  z=np.sum((R.T@(mu*p[:,None]))**2,1)/np.maximum(norm,1e-18);z[norm<1e-16]=-1
  idx=z.argmax()
  B=C[:,idx].astype(int) if z[idx]>=0 else np.zeros(n,int)
  Q=np.column_stack([Q,B]);seq.append(B)
  est=Q@np.linalg.lstsq(w*Q,w*mu,rcond=1e-11)[0]
  fits.append(est)
  F.append(np.sum(p[:,None]*est**2))
 assert min(np.array(F)-np.array(G)*m/(n-1))>=-1e-8 and F[0]>=G[0]-1e-8
 assert min(np.array(F)-np.arange(1,m+1)*G[-1]/(n-1))>=-1e-8
 return np.array(F),np.array(G),np.stack(fits),np.stack(seq)
def check():
 rows=[];rng=np.random.default_rng(381409)
 for m in range(1,9):
  n=2**m
  for rep in range(33):
   if not rep:p=np.ones(n)/n;mu=np.eye(n)
   else:
    p=rng.dirichlet(np.ones(n)*(.6 if rep%2 else 2))
    if rep%3==1 and m>1:p[:n//3]=0;p/=p.sum()
    mu=rng.normal(size=(n,rep%9+1))
   mu-=p@mu
   f,g,*_=greedy(m,p,mu)
   if rep==0:assert abs(f[-1]/g[-1]-m/(n-1))<1e-9
   rows.append(dict(m=m,rep=rep,worst=min(f/np.maximum(g,1.e-15)),last=f[-1]/g[-1],slack=min(f-m/(n-1)*g)))
 put('synthetic0',rows)
if __name__=='__main__':
 j,n=map(int,sys.argv[1:3])
 if j==0:check()
 rows=[]
 for tag,pan in [('exact',panels(j,n)),('speed',transfer(j,n))]:
  src=list(csv.DictReader(open('results/shift/lyre-'+tag+str(j)+'.csv')))
  for desc,X,W,Y,V,_,_ in pan:
   for h,col in enumerate([slice(0,6),slice(6,7)]):
    r=next(r for r in src if r['panel']==desc['panel']and int(r['unit'])==desc['unit']and int(r['h'])==h and r['kind']=='all'and r['method']=='guard')
    y,v=Y[:,col],V[:,col]
    l,L=lookup(int(r['branch']),r['word'],'all')
    s,w=send(X,l,L),send(W,l,L)
    p=np.bincount(s,minlength=8)/len(s);mu=tables(s,y)[-1]
    for rich in [False,True]:
     f,g,fits,c=greedy(3,p,mu,rich)
     assert np.max(abs(g-[float(r['a'+i])for i in '123']))<1e-9
     cost=np.mean(((fits[:,w]-v)**2).sum(2),axis=1)
     prop=(float(r['base'])-cost)/np.array([float(r['p'+i]) for i in '123'])
     rows.append(dict(panel=desc['panel'],unit=desc['unit'],h=h,mode='any'if rich else 'prefix',train=min(f/g),f1=f[0],f2=f[1],f3=f[2],l1=cost[0],l2=cost[1],l3=cost[2],audit=min(prop),word=''.join(map(str,np.array([4,2,1])@c))))
 put('recode'+str(j),rows)
