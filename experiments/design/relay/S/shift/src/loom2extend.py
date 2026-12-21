from loom2price import *
if __name__=='__main__':
 ix,size=map(int,sys.argv[1:])
 rows=[];tau=[]
 for args in cases(ix,size):
  kind,u,fold,tr,te,yt,yv=args
  row=profile(*args);rows.append(row)
  if kind=='tau':
   M=Model(tr,yt)
   def loss(key,k):
    counts=np.fromstring(row[key],sep=' ',dtype=int)
    a,b,_=M.fit(counts,k);F=a@b
    return exact(te,yv,counts,F,M.y-M.x@F)
   def meanloss(c,d):
    return .5*(loss(c,1)+loss(d,M.m))
   x=meanloss('countfix','countfix')-meanloss('count1','countd')
   assert abs(x.mean()-row['late']+row['early'])<1.e-8
   for i,v in enumerate(x):tau.append(dict(unit=u,fold=fold,item=i,diff=v))
  if len(rows)%8==0:print(ix,kind,u,len(rows),flush=True)
 save('extend'+str(ix),rows);save('tauext'+str(ix),tau)
