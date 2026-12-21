from loom2core import *
def run(kind,unit,fold,tr,te,yt,yv):
 seed=47101+sum((i+1)*ord(c)for i,c in enumerate(kind+'$'+unit+'#'+fold))
 g,d=tr.shape[1:];m=yt.shape[1]
 kmax=min(g,m)
 ks=sorted(set([k for k in [1,2,4,8,kmax] if k<=kmax and (k!=8 or g==24 or kmax==8)]))
 wide,focus=candidates(kind,g,seed)
 assert max(wide.max(),max(n.max()for n in focus))<=d
 rows=[];pairs=[];stored={};p0={}
 c0=clock();base=Model(tr,yt);ft=clock()-c0
 c0=clock();fam=[base.family(n)for n in focus];design=clock()-c0
 V=np.array([np.pad(np.cumsum(s*s),(0,kmax-len(s)),mode='edge') for s,A,b in fam])/m
 fixed=focus[V[:,-1].argmax()]
 cs=samples(te,seed+88,24)
 for k in ks:
  matched=focus[V[:,k-1].argmax()]
  def emit(name,n,model=base,how='rank'):
   a=clock();A,B,v=model.fit(n,k,how,seed);fit=clock()-a
   F=A@B;b=model.y-model.x@F
   loss=exact(te,yv,n,F,b)
   (mc,cl),x=replay(cs,n,model,A,B,yv)
   cost,bytes0=timed(x,model,n,A,B)
   vals=dict(kind=kind,unit=unit,fold=fold,k=k,method=name,counts=vstr(n),q=n.sum(),active=(n>0).sum(),
     channels=A.shape[1],targets=m,mean=base.base,v=v,rows=len(loss),mse=loss.mean(),mc=mc.mean(),clip=cl.mean(),
     us=cost,bytes=bytes0,fit_ms=1e3*(ft+fit),design_ms=1e3*design if name in ['fixed','matched','selection']else 0.)
   assert np.isfinite(loss).all()
   rows.append(vals)
   stored[k,name]=loss,cl,mc
   p0[k,name]=v
  emit('wide',wide);emit('fixed',fixed);emit('matched',matched)
  emit('selection',wide if p0[k,'wide']>=p0[k,'matched'] else matched)
  for nm,reg,cor in [('emp',0,True),('ridge',1.,True),('naive',.1,False)]:
   mod=Model(tr,yt,reg,cor)
   emit(nm,wide,mod)
  for nm in ['pca','rand','mean']:emit(nm,wide,base,nm)
  z=[]
  for n,(s,A,b) in zip(focus,fam):
   F=A[:,:k]@b[:k]
   z.append(exact(te,yv,n,F,base.y-base.x@F))
  rows.append(dict(kind=kind,unit=unit,fold=fold,k=k,method='randomplan',q=wide.sum(),active=(fixed>0).sum(),
       channels=min(k,(fixed>0).sum()),targets=m,mean=base.base,v=np.mean(V[:,k-1]),rows=len(yv),mse=np.mean(z)))
  stored[k,'randomplan']=np.mean(z,axis=0),None,None
  p0[k,'randomplan']=np.mean(V[:,k-1])
 for name in ['fixed','matched','randomplan']:
  def delta(k,l):return stored[k,name][l]-stored[k,'wide'][l]
  for row in range(len(yv)):
   d1=delta(1,0)[row];df=delta(kmax,0)[row]
   pairs.append(dict(kind=kind,unit=unit,fold=fold,row=row,method=name,
    d1=d1,df=df,interaction=df-d1,forecast1=p0[1,'wide']-p0[1,name],forecastf=p0[kmax,'wide']-p0[kmax,name],
    simple=stored[1,'wide'][0][row]-stored[kmax,'wide'][0][row],
    switch1=stored[1,'fixed'][0][row]-stored[1,'matched'][0][row],
    clip1=delta(1,1)[row]if name!='randomplan'else'',clipf=delta(kmax,1)[row]if name!='randomplan'else'',
    decision=stored[kmax,'wide'][0][row]-stored[kmax,'selection'][0][row]))
 return rows,pairs
if __name__=='__main__':
 ix,size=map(int,sys.argv[1:]);a=[];b=[]
 for args in cases(ix,size):
  x,y=run(*args);a+=x;b+=y
  if len(a)%110==0:print(ix,args[:3],len(a),flush=True)
 save('grid'+str(ix),a);save('diff'+str(ix),b)
