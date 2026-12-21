from whisperpop import *
from scipy.optimize import linprog
sid,n=map(int,sys.argv[1:])
def partition(x,w,k,prefix,rng):
 t=len(x)
 r=np.sum(x*x,1);full=w@r
 if k>=t:return full
 def refine(j,improve):
  ans=-np.inf
  for _ in range(50):
   c=np.bincount(j,weights=w,minlength=k)
   u=np.column_stack([np.bincount(j,weights=w*v,minlength=k)for v in x.T])
   ok=c>0
   z=u[ok]/c[ok,None]
   val=np.sum(c[ok]*np.sum(z*z,1))
   if not improve or val-ans<1e-14*full: return max(ans,val)
   ans=val
   j=np.argmin(np.sum(z*z,1)-2*x@z.T,axis=1)
  return ans
 if x.shape[1]==1:
  return max(refine(one(x[:,0],w,k),False),refine(prefix,False))
 best=refine(prefix,True)
 for start in range(10):
  ii=rng.choice(t,p=w/w.sum());d=np.full(t,np.inf);ids=np.empty(t,int)
  for l in range(k):
   dist=np.sum((x-x[ii])**2,1)
   ids[dist<d]=l;d=np.minimum(d,dist)
   b=d*w
   if b.sum()<1.e-16*full:break
   ii=rng.choice(t,p=b/b.sum())
  best=max(best,refine(ids,True))
 return best
def value(M,ref):
 v=M/ref;i=v.min(1).argmax();r,m=v.shape
 lp=linprog(np.r_[np.zeros(r),-1.],A_ub=np.c_[-v.T,np.ones(m)],b_ub=np.zeros(m),A_eq=np.r_[np.ones(r),0.][None,:],b_eq=[1.],bounds=(0,None),method='highs')
 assert lp.success
 return i,min(v[i]),-lp.fun
rows=[];cand=[]
for idx,t in enumerate([0,.0001,.001,.005,.01,.025,.05,.075,.10,.125,.25,.5,1.,2.,4.,8.]):
 if idx%n!=sid:continue
 M=[];Q=[]
 for g,groups in enumerate([[4],[3,1],[2,2],[2,1,1],[1,1,1,1]]):
  for lev in [1.,.6,.75,.9,1.1,1.25,1.4,1.55,1.7]:
   th=lev*np.sqrt(1+t);tab=local(t,th,121)
   _,dig,pred=design(t,th,121,tab,groups)
   p,x=laws(t,th,301,tab,groups)
   G=gain(p,x,pred);q=[]
   active=p>0
   for k in range(1,5):
    prefix=dig[:,:k]@4**np.arange(k-1,-1,-1)
    z=partition(x[active],p[active],4**k,prefix[active],np.random.default_rng(991+len(M)*7+k))
    assert z+1.e-9*max(G)>=G[k-1]
    q.append(max(z,G[k-1]))
   row=dict(t=t,g=g,lev=lev,i=len(M))
   row.update({'v'+str(k+1):v for k,v in enumerate(G)});row.update({'b'+str(k+1):v for k,v in enumerate(q)})
   M.append(G);Q.append(q);cand.append(row)
 M=np.array(M);Q=np.array(Q);ref=Q.max(0);a=M.max(0)
 i,v,mix=value(M,ref)
 j,old,_=value(M,a)
 real=oracle(t)if t else 8*np.ones(4);h=(M/real).min(1).argmax()
 # d=4, independent four-symbol leaves under null. Total normalized score <= 1.62. First packet rank <=3, later <=4.
 scale=8*t*t if t else 8
 ub=scale*1.62/(1+8*t*1.62/np.array([3,4,4,4]))
 upper=np.minimum(ub,ref[-1])
 z,cert,_=value(M,upper)
 u,globalcert,_=value(M,ub)
 rows.append(dict(t=t,best=i,worst=v,mix=mix,old=old,prior=min(M[j]/ref),real=min(M[h]/ref),full=ref[-1],lower=cert,unrestricted=globalcert,**{'ref'+str(k+1):x for k,x in enumerate(ref)}))
put('recode'+str(sid),rows);put('choices'+str(sid),cand)
