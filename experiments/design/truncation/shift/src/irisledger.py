from irisonline import *
def one(desc,s,u,t,y,z,v,order):
 V=v-v.mean(0)
 L,_,_,_=coder(lib,s[:,2:],y)
 _,D,I,S=coder(lib,t[:,2:],V)
 U=np.zeros((len(v),7));U[:,:v.shape[1]]=V;U[:,6]=V[:,0]
 T=sufficient(1-t[:,2:],U);B=relaybook('low')[0]
 packed=np.concatenate([markers(T,p,B)for p in P],axis=0)
 H=np.zeros((5145,3));C=np.zeros((5145,3),np.int32)
 assert lib.informed(ptr(packed),v.shape[1],ptr(H),ptr(C))==0
 assert abs(H.max(0)-D).max()<1e-8
 e=np.mean((V*V).sum(1));d=D.mean();h=H.mean(1).max();p=S[1].mean()
 res=[]
 for name,fn in [('native',lambda a:a[:,0]),('order',lambda a:order[a[:,0]]),('full',lambda a:L[index(a)])]:
  train,w=map(fn,(s,t))
  base=dec(train,y);opt=dec(w,v)
  ix=np.stack([(w+8)>>k for k in (2,1,0)],1)
  def sq(a):return np.mean((a*a).sum(-1))
  best=sq(v[:,None,:]-opt[ix]);raw=sq(v[:,None,:]-base[ix]);g=e-best
  saved=raw-oracle(w,v,base)
  r=(base[ix]-opt[ix]).mean(1)
  b=dec(w,r);last=0.;floor=0.
  for j in range(3):
   now=b[ix[:,j]]
   floor+=sq(now-last)*3/(3-j);last=now
  assert np.max(abs(last-r))<1e-8
  parts=np.array([d-h,h-p,p-g,floor,saved]);gap=raw-(e-d)
  assert abs(parts.sum()-gap)<1e-7 and parts.min()>-1e-7
  val=regress(fn(u),z,tables(train,y)).mean()
  res.append(dict(**desc,code=name,variance=e,ideal=e-d,source=d-h,ordercost=h-p,design=p-g,locked=floor,adapt=saved,extra=gap,base=raw,valid=val))
 return res
if __name__=='__main__':
 j,n=map(int,sys.argv[1:3]);lib=bind(sys.argv[3])
 puti('ledger'+str(j),[r for batch in feed(j,n,['added','road'])for r in one(*batch)])
