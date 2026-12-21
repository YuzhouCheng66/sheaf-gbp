"""Matched and own plans. Output one row per form and method, no answers."""
from pulsefixed import *
def record(base,m,Q,fn,ft,cache,bits,x,y,tk,prior='',pid='own',reps=9):
 p,bt=measure(lambda:fn(x),reps)
 q,st=measure(lambda:fn(x[:1]),min(31,reps*3))
 assert p.shape==y.shape and np.isfinite(p).all()and p.min()>=0 and p.max()<=1 and abs(p[:1]-q).max()<1.e-7
 e=(p-y)**2;acc=np.abs((p-y)@tk)/len(tk)
 return dict(**base,method=m,policy=pid,queries=strq(Q),k=len(Q),brier=e.mean(),pos=e[:,tk>0].mean(),neg=e[:,tk<0].mean(),mae=acc.mean(),err=.5*(1-np.mean(np.sign(p-.5)*(2*y-1))),fit_s=ft,single_s=st,batch_s=bt,cache=cache,bits=bits,prior=prior)
def report(base,method,A,B,u,Q,ft,x,y,h,prior='',policy='own'):
 # Cache the two counts (or one signed sum), and encode each new response.
 d=h['d'];K=h['key'][ids(A,d)].reshape(len(A),d)
 if Q=='raw':
  inputs=x.shape[1];W=B.copy();enc=lambda z:z
 elif Q=='signed':
  U=block_diag(*K).T;W=U.T@B/d
  assert abs(U@W-B).max()<1.e-7
  inputs=int(np.ceil(np.log2(d+1)))*len(A)
  enc=lambda z:(z.reshape(len(z),-1,d)*K).sum(2)
 else:
  _,N,H,inputs=group(h,A);W=H.T@B/np.sqrt(N.sum(0))[:,None]
  assert abs(N@W-B).max()<1.e-7
  enc=lambda z:z@N
 W=np.ascontiguousarray(W)
 return record(base,method,A,lambda z:(enc(z)@W+u).clip(0,1),ft,W.nbytes+u.nbytes,inputs,x,y,h['key'][h['I']],prior,policy)
def code(tag,b,n):
 Y,h=query(tag,b,n);F=plans()[tag,b,n];Z=test(tag,b)
 M,A,p=getfit(Y,h);assert strq(A)==F['queries']
 I=p['I'];x=np.ascontiguousarray(Z[:,p['J']]);y=Z[:,I]
 base=dict(rep=b,tag=tag,n=n);rows=[]
 cx,rx=int(F['c']),int(F['r'])
 time0=float(F['fit_s']);time1=time0+float(F['tune_s'])
 def add(m,W,u,typ,t,prior='',pol='same',Q=A):
  a,bits,_,_=group(h,Q)
  rows.append(report(base,m,Q,W,u,typ,t,np.ascontiguousarray(Z[:,a]),y,h,prior,pol))
 B=p['B'];t=p['t']
 CC=path(p,True)[cx];RR=path(p,False)[rx]
 U=projected(p,RR);K=block_diag(*M['K'][A]);L=p['U'];V=L@np.linalg.solve(L.T@K@L,L.T@K@RR)
 def toss(z):return (RR,'raw')if int(F[z]) else (CC,'counts')
 for name,W,q,stage,chosen in [('c',CC,'counts',time1,cx),('r',RR,'raw',time1,rx),('u',U,'counts',time1,rx),('metric',V,'counts',time1,rx),('gate',*toss('gate'),time1+float(F['gate_s']),F['gate']),('loo',*toss('loo'),time1,F['loo'])]:
  add(name,W,p['mu']-p['m']@W,q,stage,chosen)
 add('u0',U,p['mu']-p['m']@RR,'counts',time1,rx)
 add('split',B,t,'counts',time0,'','own')
 Q=A[:-1];add('short',*affine(M,h,Q),'counts',time0,'','own',Q)
 actual=decomposition(p,x,y,CC,RR)
 same=(Z[:,p['J']].reshape(len(Z),len(A),h['d']).sum(2)==1).mean()
 correct=np.mean(np.all(y==(h['key'][I]>0),axis=1))
 extra=[dict(**base,gate=F['gate'],loo=F['loo'],bits=F['bits'],raw=F['raw'],pred=F['gain'],single=same,perfect=correct,**dict(zip('gain extra uncentered align observed tax clip'.split(),actual)))]
 if n==64:
  ix,vt=measure(lambda:tune(Y,h,4,True));assert tuple(ix[:2])==(cx,rx)
  for m in np.random.default_rng(81347+b).permutation(['first','oas','pool','corr','dense','equal','nocross','random']):
   def pre():
    X=model(Y,h,m);Q=select(X,h);return X,Q,affine(X,h,Q)
   (X,Q,(W,v)),tt=measure(pre,3)
   typ='signed' if m=='first'else 'counts'if m in ('pool','oas','nocross')else 'raw'
   add(m,W,v,typ,tt,'','own',Q)
   add(m,*affine(X,h,A),typ,tt)
   if m=='oas':o=feed(Y,h,A,X)
  for j,(zero,ct)in enumerate([(1,1),(1,0),(0,1),(0,0)]):
   name=['nullc','nullr','oasc','oasr'][j]
   K0=p if zero else o;W=path(K0,ct,zero)[ix[j+2]]
   add(name,W,p['mu']-p['m']@W,'counts'if ct else 'raw',vt+time0,ix[j+2])
 return rows,extra
if __name__=='__main__':
 try:
  part=[code(*v)for j,v in enumerate(tasks(True)) if j%c.size==c.rank]
  O=c.gather(part,root=0)
  if c.rank==0:
   for l,f in enumerate(['sc','diff']):
    save(f,sorted([v for q in O for z in q for v in z[l]],key=lambda z:(z['tag'],z['n'],z['rep'])))
 except BaseException:traceback.print_exc();c.Abort(1)
