from irisonline import *
def evaluate(desc,s,u,t,y,z,v,order):
 rng=np.random.default_rng(int(desc['seed'])+391807)
 q,r,w=[order[a[:,0]]for a in (s,u,t)]
 a=dec(q,y);words=np.arange(8,16)
 U=np.stack([a[words>>2],a[words>>1],a[words]],axis=1)
 b=U.mean(1)
 def mass(x):
  P=np.zeros((16,8))
  for j in (0,1,2):np.add.at(P,((x[:-1]+8)>>j,x[1:]),1./3)
  return P
 def square(x):return (x*x).sum(-1)
 def construct(P):
  # Width contrasts of the full baseline, given allowed history and current prefix.
  H=[]
  for j in [0,1]:
   val=(U[:,j+1:].sum(1)-(2-j)*U[:,j])/(3-j)
   I=np.eye(2<<j)[np.arange(8)>>(2-j)]
   h=I.T@P.T
   V=np.einsum('hw,wi,wd->hid',P,I,val)
   f=V/np.maximum(h.T[:,:,None],1e-20)
   H.append(I@f)
  f,g=H
  opt=U[None,:,:,:]+np.stack([f,g-.5*f,-g-.5*f],axis=2)
  assert abs(opt.mean(2)-b).max()<1.e-8
  return opt
 fit=construct(mass(q))
 def saving(o):return (square(U)[None]-square(o)).mean(2)
 sc=saving(fit)
 P0=mass(q);training=(sc*P0).sum()/P0.sum()
 C=mass(r);cal=(sc*C).sum()/C.sum()
 flags=[]
 for rep in range(12):
  k=rng.integers(1,4,len(r))
  full=k[1:]==3
  h=(r[:-1]+8)>>(3-k[:-1])
  flags.append(sc[h[full],r[1:][full]].sum()>0.)
 for label,idx in [('time',np.arange(len(w))),('shuffle',rng.permutation(len(w)))]:
  x=w[idx];V=v[idx];P=mass(x);P/=P.sum()
  constant=construct(P.sum(0,keepdims=True));context=construct(P)
  def risk(o):return float((saving(o)*P).sum())
  hist=risk(context)-risk(constant);inc=[]
  for j,c in [(1,.5),(2,1.5)]:
   I=np.eye(1<<j)[np.arange(8)>>(3-j)]
   def proj(P):return I@((np.einsum('hw,wi,wd->hid',P,I,b))/np.maximum((P@I)[:,:,None],1e-20))
   inc.append(c*(P*square(proj(P)-proj(P.sum(0,keepdims=True)))).sum())
  assert abs(sum(inc)-hist)<1e-8
  def score(o):
   h=np.arange(16)[:,None]
   yy=V[1:,None,:]
   loss=square(yy-U[x[1:]]);res=0.
   for j in (0,1,2):
    val=o[(x[:-1]+8)>>j,x[1:]]
    res+=(loss-square(yy-val)).mean()/3
   return res
  actual=score(fit)
  assert abs(actual-risk(fit))<1e-8
  assert abs(risk(context)-actual-(P*square(context-fit).mean(2)).sum())<1e-8
  yield dict(**desc,condition=label,training=training,cal=cal,selected=np.mean(flags),fixed=risk(constant),dynamic=risk(context),history=hist,j1=inc[0],j2=inc[1],applied=actual,gated=actual*np.mean(flags),error=abs(hist-sum(inc)))
def blocks(desc,s,u,t,y,z,v,order):
 W=t[:,2:];Y=v
 for block,ix in enumerate([np.arange(len(t)),*np.array_split(np.arange(len(t)),4)]):
  x=W[ix];b=Y[ix];d=b.shape[1]
  b=b-b.mean(0);Y0=np.zeros((len(b),7));Y0[:,:d]=b;Y0[:,6]=b[:,0]
  B=relaybook('low')[0];T=sufficient(1-x,Y0)
  R=np.concatenate([markers(T,p,B)for p in P],axis=0)
  H=np.zeros((5145,3));C=np.zeros((5145,3),np.int32)
  assert lib.informed(ptr(R),d,ptr(H),ptr(C))==0
  D=H.max(0);V=np.mean((b*b).sum(1))
  if min(D)<1e-10:
   yield dict(**desc,block=block,valid=0,variance=V,up='',late='',worstP='',worstA='',meanworst='',fullworst='',penalty='',loss='')
   continue
  _,_,I,S=coder(lib,x,b)
  j=1;P0=S[j];A=H.mean(1).max()
  assert abs(np.max(D-H.max(0)))<1.e-8
  yield dict(**desc,block=block,valid=1,variance=V,up=D.mean()-A,late=A-P0.mean(),worstP=min(S[0]/D),worstA=(H/D).min(1).max(),meanworst=min(P0/D),fullworst=min(S[2]/D),penalty=S[2,-1]-P0[-1],loss=V-P0.mean())
if __name__=='__main__':
 j,N=map(int,sys.argv[1:3]);lib=bind(sys.argv[3]);a=[];b=[]
 for batch in feed(j,N,['added','road']):
  a.extend(evaluate(*batch));b.extend(blocks(*batch))
 puti('history'+str(j),a);puti('blocks'+str(j),b)
