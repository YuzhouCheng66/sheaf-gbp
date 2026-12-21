from loomcore import *
def dev(z):
 tag,b,h=z;whole=tag in ('mg','lm');cls=None
 if tag in ('long','short'):
  base='private/facet/'+tag+'-new-'
  with np.load(base+'mask.npz')as f:key=f['key'].astype(float);mask=f['mask'][b]
  with np.load(base+'train.npz')as f:Y=f['A'][b].astype(float)
  with np.load(base+'eval.npz')as f:Z=f['A'][b].astype(float)
  g=30;cls=np.arange(g)//6
 if tag=='hex':
  base='private/port/'+str(h)+'-'+str(b)
  with np.load(base+'-train.npz')as f:key=f['key'].astype(float);mask=f['mask'];Y=bits(f['raw'])
  with np.load(base+'-test.npz')as f:Z=bits(f['raw'])
  g=24;cls=np.arange(g)//4
 if tag=='tal':
  with np.load('private/glass/talis/train.npz')as f:key=f['key'].astype(float);mask=f['mask'][b];Y=(f['Y'][b]>=3).astype(float)
  with np.load('private/glass/talis/test.npz')as f:Z=(f['Y'][b]>=3).astype(float)
  g=4
 if tag=='mg':
  with np.load('private/glass/mg-train.npz')as f:Y=f['Y'][b].reshape(64,-1).astype(float);mask=f['mask'][b]
  with np.load('private/glass/mg-test.npz')as f:Z=f['Y'][b].reshape(128,-1).astype(float)
  g=32;key=np.tile(np.repeat([1.,-1],5),32)
 if tag=='lm':
  with np.load(P/'lm-train.npz')as f:Y=f['X'][b].astype(float);mask=f['mask'][b]
  with np.load(P/'lm-test.npz')as f:Z=f['X'][b].astype(float)
  g=32;key=np.tile(np.repeat([1.,-1],5),32)
 if tag=='pf':
  train,_,v,key=panel();Y=bits(train[b,:64]);Z=bits(panel('eval')[0][b]);mask=v[b];g=16
 C,T=np.flatnonzero(mask),np.flatnonzero(~mask)
 k={'long':60,'short':30,'hex':24,'tal':4,'mg':8,'lm':8,'pf':40}[tag]
 Y=Y.astype(float);assert len(Y)>=64
 I=ids(T)if whole else T
 def plan(X):
  M=fit(X,key.ravel(),g,'half','split',cls)
  A=design(M,C,T,k,whole);S=ids(A) if whole else A
  B,h0=pc.dense(M['L'],M['mu'],S,I)
  return M,A,S,B,h0
 def detail(X,M,S,B):
  U=X-X.mean(0);P0=block_diag(*M['B'])@block_diag(*M['H']).T
  L=U.T@U/len(X);E=L-P0@L@P0.T;E-=block_diag(*diagblock(E,g,X.shape[1]//g))
  D=np.linalg.solve(M['L'][np.ix_(S,S)],E[np.ix_(S,I)]-E[np.ix_(S,S)]@B)
  return E,D
 def complete(M,S,E):
  V=np.linalg.cholesky(M['L']);W=np.linalg.solve(V,E)
  a=.98/max(.98,-np.linalg.eigvalsh(np.linalg.solve(V,W.T))[0])
  return [pc.dense(M['L']+r*a*E,M['mu'],S,I)for r in [0,1/16,1/8,1/4,1/2,1]]
 def folds():
  Q=[];J=[]
  for j in range(4):
   v=np.arange(64)//16==j;X=Y[:64][~v];Z0=Y[:64][v]
   M,A,S,B,h0=plan(X);E,D=detail(X,M,S,B)
   x=Z0[:,S];y=Z0[:,I];d=(x-M['mu'][S])@D
   Q.append([np.mean(d*(y-(x@B+h0))),np.mean(d*d)])
   J.append((M,S,E,x,y))
  a,r=np.mean(Q,axis=0)
  return a,r,J
 (a,r,J),vt=measure(folds)
 def pick():
  return int(np.argmin(np.mean([[np.mean((y-(x@B+q).clip(0,1))**2)for B,q in complete(M,S,E)] for M,S,E,x,y in J],axis=0)))
 j,et=measure(pick)
 u=np.clip(a,0,r)
 ns=[64,128,256,1024] if tag in ('long','short')else [64]
 rules=[(n,u/max(1.e-15,u+(r-u)*(48/n)))for n in ns]
 out=[]
 for n,w in rules:
  X=Y[:n];assert len(X)==n
  (M,A,S,B,h0),ft=measure(lambda:plan(X),3)
  (E,D),dt=measure(lambda:detail(X,M,S,B),3)
  bt=B+w*D;ht=h0-w*(M['mu'][S]@D)
  x=np.ascontiguousarray(Z[:,S]);y=Z[:,I]
  z=x@B+h0;z1=x@bt+ht;raw=np.mean((y-z)**2);raw1=np.mean((y-z1)**2)
  if whole:
   bb,hh=gc.readout(M,A,T);fn=lambda x:counts(x.reshape(-1,8,10),np.arange(8))@bb+hh
  else:bb,hh=B,h0;fn=lambda x:x@bb+hh
  assert abs(fn(x)-z).max()<1.e-7
  p,st=measure(lambda:fn(x[:1]).clip(0,1),21)
  p,tt=measure(lambda:(x[:1]@bt+ht).clip(0,1),21)
  vals={}
  if n==64:
   U,ct=measure(lambda:complete(M,S,E))
   for i,(F,q)in enumerate(U):vals['a'+str(i)]=np.mean((y-(x@F+q).clip(0,1))**2)
   vals['cv']=vals['a'+str(j)];vals['ct']=ct
  else:vals={v:''for v in ['a0','a1','a2','a3','a4','a5','cv','ct']}
  out.append(dict(rep=b,tag=tag,lang=h,n=n,base=np.mean((y-z.clip(0,1))**2),tangent=np.mean((y-z1.clip(0,1))**2),a=a,r=r,weight=w,forecast=w*u,actual=raw-raw1,j=j,fit_s=ft,extra_s=dt,valid_s=vt,grid_s=et,base_single=st,tan_single=tt,base_cache=bb.nbytes+hh.nbytes,tan_cache=bt.nbytes+ht.nbytes,**vals))
 return out
if __name__=='__main__':
 jobs=[(tag,b,0)for tag in ('long','short','mg','tal')for b in range(361 if tag=='tal' else 64)]
 with (R/'port-index.csv').open()as f:jobs += [('hex',int(r['rep']),int(r['lang']))for r in csv.DictReader(f)]
 jobs.extend([('lm',b,0)for b in range(32)]+[('pf',b,0)for b in range(64)])
 collect('edge',jobs,dev)
