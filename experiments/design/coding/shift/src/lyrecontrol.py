from lyrespeed import *
def monotone():
 B=[]
 for i,j in it.product((0,2),repeat=2):
  for f in range(2,16,2):
   a=np.array([(f>>(2*(x==i)+(y==j)))&1 for x,y in it.product(range(3),repeat=2)])
   B.append(tuple(a^a[0]))
 allrows,defs=relaybook('all')
 mask=np.array([i for i,row in enumerate(allrows)if tuple(row)in set(B)])
 assert len(mask)==24
 return allrows[mask],mask
def moment(s,w,y,v):
 out=[];tr=[]
 for h in range(1,4):
  a=(np.arange(2**h)[:,None]>>np.arange(h))&1
  i=s>>(3-h);j=w>>(3-h)
  for deg in [1,2,3]:
   features=np.column_stack([a[:,list(q)].prod(1)for p in range(1,min(deg,h)+1)for q in it.combinations(range(h),p)]).astype(float)
   z=features-features[i].mean(0)
   mean=y.mean(0)
   M=mean+z@(np.linalg.pinv(z[i].T@z[i],rcond=1e-11)@(z[i].T@(y-mean)))
   M[np.bincount(i,minlength=len(M))==0]=mean
   if deg==3:assert np.max(abs(M-tables(s,y)[h-1]))<1e-7
   out.append(np.mean(((v-M[j])**2).sum(1)))
   tr.append(np.mean(((y-M[i])**2).sum(1)))
 return np.array(out).reshape(3,3).T,np.array(tr).reshape(3,3).T
def control(j,n,dll):
 out=[]
 B,mask=monotone()
 for tag,pan in [('exact',panels(j,n)),('speed',transfer(j,n))]:
  src=list(csv.DictReader(open('results/shift/lyre-'+tag+str(j)+'.csv')))
  for desc,X,W,Y,V,_,_ in pan:
   def orig(h,m):
    return next(r for r in src if r['panel']==desc['panel']and int(r['unit'])==desc['unit']and int(r['h'])==h and r['kind']=='all'and r['method']==m)
   D=np.array([[float(orig(h,'guard')['d'+i])for i in '123']for h in range(2)])
   _,I,S,c=run(dll,sufficient(X,Y),B,[1],D.copy())
   for h,col in enumerate([slice(0,6),slice(6,7)]):
    y,v=Y[:,col],V[:,col];base=np.mean((v*v).sum(1))
    for m,name in enumerate(('guard','mean')):
     r=orig(h,name);p=np.array([float(r['p'+i])for i in '123'])
     def storeit(variant,loss,tr,tm=0.):
      assert np.all(base-loss<=p+1.e-9)
      out.append(dict(panel=desc['panel'],unit=desc['unit'],h=h,method=name,variant=variant,l1=loss[0],l2=loss[1],l3=loss[2],audit=min((base-loss)/p),train=min(tr/D[h]),sec=tm))
     ix=I[h,m];u,z=divmod(int(ix[0]),24**3);idx=u*51**3+np.ravel_multi_index(tuple(mask[list(np.unravel_index(z,(24,)*3))]),(51,)*3)
     l,L=lookup(idx,ix[1:],'all')
     tr,loss=estimate(send(X,l,L),send(W,l,L),y,v)
     assert np.max(abs(tr-S[h,m]))<1.e-9
     if name=='guard':assert min(tr/D[h])<=float(r['train'])+1e-9
     else:assert sum(tr)<=sum(float(r['a'+i])for i in '123')+1e-9
     storeit('mono',loss,tr,c)
     l,L=lookup(int(r['branch']),r['word'],'all')
     s,w=send(X,l,L),send(W,l,L)
     loss,t=moment(s,w,y,v)
     assert np.max(abs(loss[2]-np.array([float(r['l'+i])for i in '123'])))<1e-9
     for a,key in enumerate(['affine','pair','cubic']):storeit(key,loss[a],np.mean((y*y).sum(1))-t[a])
     # Direct analog interface: ternary messages sent intact over wider links
     ix=X@(3**np.arange(6));jx=W@(3**np.arange(6))
     A=np.zeros((729,y.shape[1]));np.add.at(A,ix,y)
     A/=np.maximum(1,np.bincount(ix,minlength=729))[:,None]
     raw=np.mean(((A[jx]-v)**2).sum(1))
     for a in out[-4:]:a['raw']=raw
 put('ctrl'+str(j),out)
if __name__=='__main__':control(int(sys.argv[1]),int(sys.argv[2]),bind(sys.argv[3]))
