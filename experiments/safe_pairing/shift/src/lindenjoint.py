from lindenrun import *
import itertools as it
def construct():
 # Integer version of the trilinear estimator symmetrized across the three positions.
 acts=list(it.product(range(3),(-1,1),(-1,1)))
 u=3*np.eye(3,dtype=np.int64)-1
 def H(i,j,k):
  a,b,c=[u[acts[l][0]]*acts[l][1] for l in (i,j,k)]
  d,e,f=[u[acts[l][0]]*acts[l][2] for l in (i,j,k)]
  return (e@f)*a-(b@f)*d+(b@c)*d-(e@c)*a
 raw=np.array([sum(H(*v) for v in it.permutations(p)) for p in it.product(range(12),repeat=3)])
 assert (raw.sum(1)==0).all()
 bound=-raw.min();denom=6*27
 q=bound+raw
 assert q.min()==0 and (q.sum(1)==3*bound).all()
 def actprobs(i,j,sign):
  return np.asarray([((sign[:,0]==r)&(sign[:,1]==s)).mean()/6 if m==i else 0 for m,r,s in acts])
 print('corner maximum negative numerator',bound,'denominator',denom,'min probability numerator',q.min(),flush=True)
 return acts,raw.reshape(12,12,12,3)/(3.*bound),denom/(3.*bound)
def center(Y):return Y-Y.mean()
def evalcase(t,ix,X,S):
 # first, second, third entry: 01|23, 02|13 and 03|12.
 R=[];B=[];Z=[]
 for i,j,k,l in [(0,1,2,3),(0,2,1,3),(0,3,1,2)]:
  h=np.r_[(X[:,i]-X[:,j])**2,(X[:,k]-X[:,l])**2]
  d=1-np.r_[abs(S[:,i]-S[:,j]),abs(S[:,k]-S[:,l])]
  R.append(h.mean());B.append(d.mean())
  for r,s in it.product((-1,1),repeat=2):
   Z.append(((h if r==1 else 1-h)*(d if s==1 else 1-d)).mean()/3)
 p=np.array(Z);assert p.min()>=0 and abs(p.sum()-1)<1e-10
 # Exact expectation by conditioning on the two independent rounding coins.
 direct=np.einsum('i,j,k,ijkl->l',p,p,p,kernel)
 a=center(np.array(R));b=center(np.array(B));v=a*2/3;w=b*2/3
 expected=delta*((w@w)*v-(v@w)*w+(v@v)*w-(v@w)*v)
 determinant=(v@v)*(w@w)-(v@w)**2
 gain=1.5*delta*determinant
 err=max(abs(expected-direct).max(),abs(a@direct-gain),abs(b@direct-gain))
 assert err<1e-12 and min(direct)>-1/3-1e-12
 # A feasible max-min value on the matching simplex occurs at a vertex or a line crossing.
 options=list(np.eye(3));v0=a/4-b/2
 for i,j in it.combinations(range(3),2):
  if v0[i]*v0[j]<0:
   f=v0[j]/(v0[j]-v0[i]);options.append(np.eye(3)[i]*f+np.eye(3)[j]*(1-f))
 best=max(min(r@a/4,r@b/2)for r in options)
 assert best>=gain/4-1.e-12
 c=(a@b)/(np.linalg.norm(a)*np.linalg.norm(b))if (a@a)*(b@b)>1e-20 else 0
 row=dict(task=t,subset='-'.join(map(str,ix)),N=len(X),det=determinant,delta=delta,err=err,cos=c,oracle=best,
          onestepA=(a@a)/12,onestepB=(b@b)/6,crossA=(a@b)/12,crossB=(a@b)/6,weightedA=(a+.5*b)@a/18,weightedB=(a+.5*b)@b/9,
          bothA=gain/4,bothB=gain/2,**{'a%d'%k:v for k,v in enumerate(R)},**{'b%d'%k:v for k,v in enumerate(B)})
 return row
if __name__=='__main__':
 acts,kernel,delta=construct();out=[]
 for j,t,N,X,C,desc in group('route'):
  s=np.minimum(C[0]/10.,1.)
  for ix in it.combinations(range(12),4):
   out.append(evalcase(t,ix,X[:,ix],s[:,ix]))
 print(len(out),delta,max(r['err']for r in out),flush=True)
 save('joint0',out)
