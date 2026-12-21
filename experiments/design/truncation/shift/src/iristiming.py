from iriscommon import *
def run_one(desc,s,u,t,y,z,v,order):
 L,D,I,S=coder(lib,s[:,2:],y)
 T0=np.zeros((len(y),7));T0[:,:y.shape[1]]=y;T0[:,6]=y[:,0]
 T=sufficient(1-s[:,2:],T0);B=relaybook('low')[0]
 packed=np.concatenate([markers(T,p,B)for p in P],axis=0)
 assert packed.shape==(5145,8,8)
 h=y.shape[1];V=np.zeros((5145,3));C=np.zeros((5145,3),np.int32)
 assert lib.informed(ct.c_void_p(packed.ctypes.data),h,ct.c_void_p(V.ctypes.data),ct.c_void_p(C.ctypes.data))==0
 assert abs(V.max(0)-D).max()<1e-8
 H=V.sum(1);HG=(V/D).min(1);j=H.argmax();i=I[1,0]
 assert H[j]+1e-8>=H[i]>=sum(S[1])-1e-8
 assert (HG.max()+1e-8)>=HG[I[0,0]]>=min(S[0]/D)-1e-8
 def recode(i):
  raw=packed[i];a,b,c=C[i]
  U=np.arange(8)
  labels=2*((a>>U)&1)+(((b|c)>>U)&1)
  W=np.array([(q>>U)&1 for q in range(128,255)])
  def e(q):
   r=q@raw;return (r[:,1:h+1]**2).sum(1)/np.maximum(r[:,0],1e-30)
  G=e(W)+e(1-W)
  return np.stack([W[G.argmax()],labels,U])
 def evalx(i):
  branches=recode(i)
  _,z=lookup(int(i),list(range(8)),'low')
  code=z[index(s)];test=z[index(t)]
  errs=[]
  for k,b in enumerate(branches):
   pred=tables(b[code],y)[-1]
   loss=np.mean(((y-pred[b[code]])**2).sum(1));gain=np.mean((y*y).sum(1))-loss
   assert abs(gain-V[i,k])<1e-8
   errs.append(np.mean(((v-pred[b[test]])**2).sum(1)))
  return np.mean(errs)
 mP=sum(S[1])/sum(D);mA=H[j]/sum(D);wP=min(S[0]/D);wA=HG.max()
 lossP=estimate(L[index(s)],L[index(t)],y,v)[1].mean()
 return dict(**desc,special=sum(D),mP=mP,mA=mA,wP=wP,wA=wA,mid=H[i]/sum(D),early=(1-mA),late=mA-mP,prefix=lossP,flex=evalx(j),same=evalx(i))
if __name__=='__main__':
 j,n=map(int,sys.argv[1:3]);lib=bind(sys.argv[3])
 puti('timing'+str(j),[run_one(*batch)for batch in feed(j,n,['added','road'])])
