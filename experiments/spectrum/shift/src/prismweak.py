"""Asymptotics of the matched affine error for independently attenuated binary reports."""
from prismtree import *
def trial(row,mode):
 m,b,e,tid,rep=[int(row[k])for k in ('m','b','e','topology_id','rep')]
 name,_,edges=list(shapes(m))[tid];assert name==row['topology']
 J,h,mid=[np.fromstring(row[k],sep=' ') for k in ('J','h','mid')]
 J=J.reshape(-1,2);n=m+b;x=spins(n)
 a,c=np.array(edges).T
 if mode not in ('tips','endpoints','all'):h[:m]=0.
 if mode not in ('junctions','endpoints','all'):h[m:]=0.
 if mode not in ('middle','all'):mid[:]=0.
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
 high=evaluate(.5);lo=evaluate(.02);hi=evaluate(.04)
 sl=np.log2(hi[:k]/lo[:k])
 exp=np.where(np.arange(k)<P,2.,3.)
 return dict(m=m,topology=name,rep=rep,mode=mode,b=b,expected=k,covcheck=check,p=P,full=Q,pw=W,fullw=H,
             half=nr(high),small=nr(lo),gap=sup(sl-exp),minleading=sp[k-1],minw=sw[k-1],
             low=vec(lo),high=vec(hi),slopes=vec(sl))
if __name__=='__main__':
 with OUT.open()as f:rows=[trial(z,mode)for z in csv.DictReader(f)if z['mode']=='biased'and int(z['m'])>=3
                           for mode in ['zero','junctions','tips','endpoints','middle','all']]
 with Path('results/shift/prism-weak.csv').open('x')as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 print('weak',len(rows),'max slope gap',max(z['gap'] for z in rows),flush=True)
