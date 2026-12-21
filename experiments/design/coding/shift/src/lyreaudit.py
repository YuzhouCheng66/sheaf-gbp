"""Cross-check compressed solver via literal observation lookups, all 4^8 early assignments, no pruning."""
from lyrecontrol import *
from lyrenet import network
def exhaustive(lib):
 full,B=relaybook('all')
 assert len(P)==15 and full.shape==(51,9)
 x=np.array(list(it.product(range(3),repeat=6)))
 cells=np.array(list(it.product(range(4),repeat=8)))
 subsets=np.stack([(cells==j)@(1<<np.arange(8))for j in range(4)],1)
 m=(np.arange(256)[:,None]>>np.arange(8))&1
 out=[]
 for t in range(6):
  rng=np.random.default_rng(1200+t)
  counts=rng.integers(0,8,len(x));X=x.repeat(counts,axis=0)
  Y=rng.normal(size=(len(X),7))
  Y-=Y.mean(0)
  T=sufficient(X,Y)
  indices=rng.choice(51**3,10,replace=False)
  pairidx=t*2;arr=markers(T,P[pairidx],full)[indices].copy()
  D=np.zeros((2,3));I=np.full((2,3,9),-1,np.int32);S=np.zeros((2,3,3))
  for passid in (0,1):
   for h in (0,1):assert lib.design(len(arr),*(ct.c_void_p(a.ctypes.data)for a in (arr,D[h],I[h],S[h])),2*h+passid,0)==0
  allg=[[],[]]
  for j,i in enumerate(indices):
   l,L=lookup(pairidx*51**3+i,'01234567','all');z=send(X,l,L)
   C=np.zeros((8,8));np.add.at(C,z,np.column_stack([np.ones(len(z)),Y]));C/=len(z)
   assert abs(C-arr[j]).max()<1e-12
   q=m@C
   for h,col in enumerate((slice(1,7),slice(7,8))):
    E=(q[:,col]**2).sum(1)/np.maximum(q[:,0],1e-14)
    b=np.array([max(E[u]+E[k^u]for u in range(256) if u&k==u)for k in range(256)])
    a=subsets[:,0]+subsets[:,1]
    allg[h].append(np.stack([E[a]+E[255-a],E[subsets].sum(1),b[subsets].sum(1)],1))
  for h,col in enumerate((slice(0,6),slice(6,7))):
   G=np.vstack(allg[h]);d=G.max(0);W=(G/d).min(1)
   err=[abs(d-D[h]).max(),abs(W.max()-min(S[h,0]/d)),abs(G.sum(1).max()-S[h,1].sum()),abs(W[G[:,2]>=d[2]-1.e-12].max()-min(S[h,2]/d))]
   for k in range(3):
    ids=I[h,k];l,L=lookup(pairidx*51**3+indices[ids[0]],ids[1:],'all')
    z=send(X,l,L);tr,_=estimate(z,z,Y[:,col],Y[:,col]);err.append(abs(tr-S[h,k]).max())
   assert max(err)<1.e-10
   out.append(dict(seed=t,h=h,trees=len(arr),assignments=len(cells),err=max(err)))
 put('audit0',out)
def timed(lib):
 raw=[]
 # One fixed sextet from each district. Repeat three times, rotate method order.
 for tag,gen in [('exact',panels(0,100)),('speed',transfer(0,100))]:
  for desc,x,w,Y,V,_,_ in gen:
   for i in range(3):
    names=['all','mono','neural']
    for name in names[i:]+names[:i]:
     t0=time.perf_counter()
     if name=='neural':
      for h,col in enumerate((slice(0,6),slice(6,7))):
       net=network(x,Y[:,col],w,V[:,col],63000+int(desc['panel'])*500+h)
     else:
      if name=='mono':B,mask=monotone()
      else:B=relaybook('all')[0]
      D,I,S,s=run(lib,sufficient(x,Y),B,[0,1])
      for h,col in enumerate((slice(0,6),slice(6,7))):
       for ix in I[h]:
        r=ix[0]
        if name=='mono':
         a,b=divmod(int(r),24**3)
         r=a*51**3+np.ravel_multi_index(tuple(mask[list(np.unravel_index(b,(24,)*3))]),(51,)*3)
        l,L=lookup(r,ix[1:],'all')
        estimate(send(x,l,L),send(w,l,L),Y[:,col],V[:,col])
     raw.append(dict(panel=desc['panel'],run=i,method=name,sec=time.perf_counter()-t0))
 put('timed0',raw)
if __name__=='__main__':
 lib=bind(sys.argv[1]);exhaustive(lib);timed(lib)
