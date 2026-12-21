from lyrebase import *
def solve(lib,batch,tag):
 rows=[]
 for desc,X,W,Y,V,_,_ in batch:
  T=sufficient(X,Y)
  B,_=relaybook('all')
  D,I,S,sec=run(lib,T,B,[0,1])
  assert (I>=0).all() and np.max(abs(S[:,2,2]-D[:,2]))<1e-10
  branches={'all':(I,S,sec)}
  for cls in ('low','high'):
   _,I0,S0,s=run(lib,T,relaybook(cls)[0],[1],D.copy())
   branches[cls]=I0,S0,s
  P1,_,_,auditsec=run(lib,sufficient(W,V),B,[0])
  for h,col in enumerate([slice(0,6),slice(6,7)]):
   d=D[h];p=P1[h]
   y=Y[:,col];v=V[:,col]
   base=np.mean((v*v).sum(1))
   for cls,(ids,sol,cost) in branches.items():
    for j,m in enumerate(['guard','mean','full']if cls=='all'else ['guard','mean']):
     i=ids[h,j];assert i[0]>=0
     l,L=lookup(i[0],i[1:],cls)
     z=send(X,l,L);w=send(W,l,L)
     train,test=estimate(z,w,y,v)
     assert np.max(abs(train-sol[h,j]))<1.e-9
     assert np.all(train<=d+1.e-9) and np.all(base-test<=p+1.e-9)
     assert min(S[h,0]/d)+1.e-9>=min(train/d) and S[h,1].sum()+1.e-9>=train.sum()
     rows.append(dict(**desc,h=h,kind=cls,method=m,branch=i[0],leaves=''.join(map(str,l)),word=''.join(map(str,i[1:])),train=min(train/d),a1=train[0],a2=train[1],a3=train[2],d1=d[0],d2=d[1],d3=d[2],p1=p[0],p2=p[1],p3=p[2],l1=test[0],l2=test[1],l3=test[2],base=base,worst=min((base-test)/d),audit=min((base-test)/p),sec=cost,auditsec=auditsec))
  print(desc,'search',sec,'audit',auditsec,flush=True)
 put(tag,rows)
if __name__=='__main__':
 j,n=map(int,sys.argv[1:3])
 solve(bind(sys.argv[3]),panels(j,n,sys.argv[5].split(','),sys.argv[6]if len(sys.argv)>6 else ''),sys.argv[4]+str(j))
