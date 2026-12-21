"""Follow-up. Stable exact Walsh evaluation, matched correction and cancellation stress."""
from prismtree import *
def trial(row,mode):
 m,b,e,tid,rep=[int(row[k])for k in ('m','b','e','topology_id','rep')]
 name,_,edges=list(shapes(m))[tid];assert name==row['topology']
 J,h,mid=[np.fromstring(row[k],sep=' ') for k in ('J','h','mid')]
 J=J.reshape(-1,2);n=m+b;x=spins(n)
 a,c=np.array(edges).T
 if mode not in ('tips','endpoints','all'):h[:m]=0.
 if mode not in ('junctions','endpoints','all'):h[m:]=0.
 if mode not in ('middle','all','cancel'):mid[:]=0.
 if mode=='cancel':
  # Keep a biased internal midpoint, force terminal E[i|+]=-E[i|-].
  for l,(i,j) in enumerate(edges):
   if min(i,j)<m:
    q,r=J[l] if i<j else J[l,::-1]
    h[min(i,j)]=-.25*sum(np.log(np.cosh(mid[l]+r*f+q)/np.cosh(mid[l]+r*f-q)) for f in [-1,1])
 eta=mid+x[:,a]*J[:,0]+x[:,c]*J[:,1]
 logp=x@h+np.logaddexp(eta,-eta).sum(1)
 p=np.exp(logp-logp.max());p/=p.sum()
 table=np.c_[x,np.tanh(eta)]
 u=table-p@table;v=u[:,:m];S=v.T@(p[:,None]*v);V=u.T@(p[:,None]*v)
 z=spins(m);w=p.reshape(len(z),-1).sum(1)
 L=postmean(table,p,m,b)
 k=b;check=b
 for l,(i,j) in enumerate(edges):
  if min(i,j)>=m:
   k+=int(mid[l]!=0)
   t=spins(2);check+=int(abs(np.prod(t,axis=1)@np.tanh(t@J[l]+mid[l]))>1.e-10)
  else:
   leaf=min(i,j);o=max(i,j);k+=int(h[leaf]!=0 or mid[l]!=0)
   cv=[]
   for val in [-1,1]:
    r=p*(x[:,o]==val);r/=r.sum()
    cv.append((r*(x[:,leaf]-r@x[:,leaf]))@table[:,[leaf,n+l]])
   if mode=='cancel':assert abs(cv[0][0]-cv[1][0])<1.e-12 and abs(cv[0][1]-cv[1][1])>1.e-10
   check+=int(sup(cv[0]-cv[1])>1.e-10)
 def cumulant(I):
  out=u.T@(p*v[:,I].prod(1))
  if len(I)==3:
   i,j,l=I;out-=V[:,i]*S[j,l]+V[:,j]*S[i,l]+V[:,l]*S[i,j]
  return out
 def block(terms):
  Y=np.stack([cumulant(t)for t in terms if len(t)==2],1)
  T=np.stack([cumulant(t)for t in terms if len(t)==3],1)
  return nr(sv(Y)),nr(sv(np.c_[Y,T])),sv(np.c_[Y,T])
 P,Q,sp=block(list(combinations(range(m),2))+list(combinations(range(m),3)))
 W,H,sw=block(sparse_terms(m,adjacency(n,edges),0))
 def evaluate(eps):
  kernel=np.prod((1+eps*z[:,None,:]*z[None,:,:])/2,axis=-1)
  B=w[:,None]*kernel;prob=B.sum(0);target=B.T@L/prob[:,None]
  A=np.c_[np.ones(len(z)),z];r=np.sqrt(prob)[:,None]
  Y=(target-fit(A,target,r))*r
  return sv(Y)
 # Exact cross moments under binary symmetric channels, no tiny residual subtraction.
 combs=[I for l in range(m+1)for I in combinations(range(m),l)]
 F=np.column_stack([z[:,I].prod(1)for I in combs]);mu=w@z;t=w@F
 C=(L-w@L).T@(w[:,None]*F)
 inc=np.array([[i in I for I in combs]for i in range(m)])
 lens=inc.sum(0);low=lens<=1
 D=np.array([[t[combs.index(tuple(j for j in I if j!=i))]for I in combs]for i in range(m)])
 K=np.stack([cumulant(I)if len(I)in (2,3) else np.zeros(table.shape[1])for I in combs],1)
 def calc(eps):
  a2=eps**2
  B=V@np.linalg.inv((1-a2)*np.eye(m)+a2*S)
  fac=eps**lens
  cross=(C-B@np.where(inc,D-a2*mu[:,None]*t,a2*C[:m]))*fac
  cross[:,low]=0.
  prob=F@(fac*t)/len(z);root=np.sqrt(prob)[:,None]
  residual=F@cross.T/(len(z)*root)
  coeff=F@(K*fac).T
  app=(coeff-fit(F[:,low],coeff,root))*root
  base=np.square(residual).sum()
  linear=eps*((z-eps*mu)@B.T)*root
  return sv(residual),base,np.square(residual-app).sum(),base/(base+np.square(linear).sum())
 direct=evaluate(.04);gap=sup(direct-calc(.04)[0])
 assert gap<1.e-11
 item=dict(m=m,topology=name,rep=rep,mode=mode,expected=k,covcheck=check,p=P,full=Q,pw=W,fullw=H,
           direct=gap,minpair=sv(K[:,lens==2])[P-1] if P else 0.)
 for power in [2,4,6,8,10,12,14]:
  eps=.02*10.**(2-power)
  lo,base,err,frac=calc(eps);hi=calc(2*eps)[0]
  sl=np.log2(hi[:k]/lo[:k]);gap=sup(sl-np.where(np.arange(k)<P,2.,3.))
  item['gap'+str(power)]=gap;item['cond'+str(power)]=float(lo[0]/lo[k-1])
  if power==6:item['slopes']=vec(sl)
 for tag,eps in [('h',.5),('q',.25),('d',.1),('s',.04),('t',.02)]:
  _,base,err,frac=calc(eps)
  item['frac'+tag]=frac;item['error'+tag]=err/base;item['base'+tag]=base
 return item
if __name__=='__main__':
 with OUT.open()as f:rows=[trial(z,mode)for z in csv.DictReader(f)if z['mode']=='biased'and int(z['m'])>=3
                           for mode in ['zero','junctions','tips','endpoints','middle','all','cancel']]
 with Path('results/shift/prism-stable.csv').open('x')as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 print('weak',len(rows),'max slope gap',max(z['gap6'] for z in rows),flush=True)
