from jaderecheck import *
def test(desc,tr,seq):
 x,y=map(np.concatenate,zip(*tr));p=np.bincount(x,minlength=8)/len(x)
 A=tables_seq(tr);Q=D['all'];full=dec(x,y-y.mean(0))[8:]+y.mean(0)
 rng=np.random.default_rng(int(desc['seed'])+102419)
 n=0;scores={};err=0.
 def add(k,v):scores[k]=scores.get(k,0)+v
 for w,y in seq:
  cut=len(w)//2
  if not cut:continue
  post=w[cut:];n+=len(post)
  W=T[post].sum(0);lab=y[cut:]
  add('fixed',sq(A[lookup12[post]]-lab[:,None,:]).mean(1).sum())
  s=T[post].T@lab
  u=lookup12[w[:cut,None],rng.integers(0,3,(cut,12)).T]
  Z=np.array([np.bincount(r,minlength=12)for r in u.T])
  def risk(k,F):
   a=(sq(A)-sq(F))@W
   b=2*((F-A)*s).sum((1,2))
   add(k,a+b)
   if k.endswith('keep') or k.endswith('tree'):
    nonlocal err
    err=max(err,abs(b).max()/len(post),abs(T@(F-A)).max())
  risk('raw',np.array([predict(z,A,Q,1.)for z in Z]))
  for flag,l in [('',0),('prior',1000)]:
   q=np.tile((p*len(x)+1./8)/(len(x)+1),(12,1));tot=cut+l
   for _ in range(50):
    q=(q*((Z/np.maximum(1.e-20,q@T))@T.T)+l*p)/tot
   counts=(q*tot)@T
   F=np.array([predict(z,A,Q,1.)for z in counts])
   risk(flag+'keep',F)
   trees=np.stack([[predict(z,A,D['omit'+str(i)],1.)for z in counts]for i in range(3)])
   sel=((sq(A)-sq(trees))*counts-sq(trees-A)).sum(-1).argmax(0)
   risk(flag+'tree',trees[sel,np.arange(12)])
   num=np.einsum('nw,wu,wd->nud',q,T,full)
   plug=np.where(counts[:,:,None]>1.e-10,tot*num/np.maximum(counts[:,:,None],1.e-15),A)
   risk(flag+'plug',plug)
   for g in [0,1,10]:
    H=(counts+1)[:,:,None]*np.eye(12)+g*tot*((T.T*q[:,None,:])@T)
    rhs=tot*num-counts[:,:,None]*A
    risk(flag+'g'+str(g),A+np.linalg.solve(H,rhs))
 assert err<1.e-7
 return dict(**desc,n=n,err=err,**{k:np.mean(v)/n for k,v in scores.items()})
if __name__=='__main__':
 j,n=map(int,sys.argv[1:3]);lib=dll(sys.argv[3]);out=[]
 if j in [0,1]:
  train,evaluation=opsd()if not j else data()
  fn=encode(lib,train);tr=fn(train)
  for ix,(name,p,seq)in enumerate(evaluation):
   out.append(test(dict(domain=name,unit=p,h='primary',seed=147001+100*j+ix),tr,fn(seq)))
 for desc,tr,ev,seed in prior(j,n):out.append(test(desc,tr,ev))
 putj('natural'+str(j),out)
