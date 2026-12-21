from lyrespeed import *
def optimize(lib,x,y,w,v):
 t0=time.perf_counter()
 F=np.column_stack((np.ones(len(y)),y))
 def energy(m):return (m[:,1:]**2).sum(1)/np.maximum(m[:,0],1)
 def choose(val,j):return val[j] if j<len(val)else np.inf
 p=1<<np.arange(5,-1,-1)
 cuts=[];cache=[]
 for i in range(6):
  val,id=np.unique(x[:,i],return_inverse=True)
  id=id.reshape(-1)
  H=np.array([np.bincount(id,weights=g,minlength=len(val))for g in F.T]).T
  h=H.cumsum(0)
  j=(energy(h)+energy(h[-1]-h)).argmax()
  cuts.append(choose(val,j+1));cache.append((val,id))
 cuts=np.array(cuts)
 # Binary symbol one denotes the lower cell, consistent with relaybook('low').
 B,_=relaybook('low')
 def tree():
  b=(x>=cuts).astype(int)
  Y=np.zeros((len(y),7));Y[:,:y.shape[1]]=y
  if y.shape[1]==1:Y[:,6]=Y[:,0]
  else:Y[:,6]=Y[:,0]
  D,I,S,_=run(lib,sufficient(b,Y),B,[0,1])
  idx=I[0,1]
  l,L=lookup(idx[0],idx[1:],'low')
  assert (l==0).all()
  return L,S[0,1].sum()
 def assess(L,score):
  z=L[(x<cuts)@p];u=L[(w<cuts)@p]
  a,b=estimate(z,u,y,v)
  assert abs(a.sum()-score)<1e-8
  return a,b,time.perf_counter()-t0
 def sweep(L,score):
  G=score*len(x)
  for i,(val,id) in enumerate(cache):
   bits=x<cuts;bits[:,i]=False;u=bits@p
   z=L[u];s=L[u+p[i]]
   # Worker cut j sends one on input values with ranks 0,...,j-1.
   # Sufficient statistics at each prefix update by differences of per-value sums.
   H=np.zeros((len(val)+1,8,F.shape[1]))
   np.add.at(H,(id+1,s),F);np.add.at(H,(id+1,z),-F)
   np.add.at(H[0],z,F)
   q=H.cumsum(0);gain=0
   for k in [8,4,2]:
    gain=gain+energy(q.reshape(-1,F.shape[1])).reshape(-1,k).sum(1)
    q=q.reshape(len(val)+1,k//2,2,-1).sum(2)
   loc=np.searchsorted(val,cuts[i])
   assert abs(gain[loc]-G)<1.e-7
   j=gain.argmax()
   if gain[j]>G+1.e-9:cuts[i]=choose(val,j);G=gain[j]
  return G/len(x)
 L,score=tree()
 out=[assess(L,score)]
 for step in range(3):
  prev=sweep(L,score)
  L,score=tree()
  assert score+1.e-9>=prev
  out.append(assess(L,score))
 return out
if __name__=='__main__':
 j,n=map(int,sys.argv[1:3]);lib=bind(sys.argv[3]);out=[]
 for pan in [panels(j,n),transfer(j,n)]:
  for desc,_,_,Y,V,x,w in pan:
   for h,col in enumerate([slice(0,6),slice(6,7)]):
    for i,(a,b,t) in enumerate(optimize(lib,x,Y[:,col],w,V[:,col])):
     out.append(dict(panel=desc['panel'],unit=desc['unit'],h=h,step=i,l1=b[0],l2=b[1],l3=b[2],train=a.sum()/3,sec=t))
 put('alternate'+str(j),out)
