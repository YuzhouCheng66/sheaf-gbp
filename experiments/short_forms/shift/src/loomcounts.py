"""Reuse the two deployed counts. Only fitted affine coefficients change."""
from loomcore import *
key=np.tile(np.repeat([1.,-1.],5),32)
def build(Y,C,T):
 M=fit(Y,key,32,'half');A=design(M,C,T,8,True);S=ids(A);I=ids(T)
 U=M['mu'][S];R=M['mu'][I]
 B,h=gc.readout(M,A,T)
 Q=block_diag(*M['Q'][A]);H=block_diag(*M['H'][A]);V=block_diag(*M['V'][A])
 L=block_diag(*M['B'][T]);F=block_diag(*M['H'][T])
 X=Y-Y.mean(0);x=X[:,S]@H;z=X[:,I];e=z-(z@F)@L.T
 J=x.T@e/len(X);G=M['C'][np.ix_(ids(A,2),ids(A,2))]
 D=V@np.linalg.solve(G,J)
 bias=U@Q
 return M,A,B,D,bias,Q,U,R
def ridge(Y,S,I,U,R,B,Q,comp):
 X=Y[:,S]-U;E=Y[:,I]-R-X@Q@B
 if comp:X=X@Q/np.sqrt(10.)
 G=X.T@X;Z=X.T@E
 paths=[B if comp else Q@B]
 for lam in (10.,1.,.1,.01,.001,.0001):
  W=np.linalg.solve(G+len(Y)*lam*np.eye(len(G)),Z)
  paths.append(paths[0]+(W/np.sqrt(10.) if comp else W))
 return np.stack(paths)
def run(task):
 tag,b=task;Y,Z,m=sets[tag];Y=Y[b];Z=Z[b];C,T=np.flatnonzero(m[b]),np.flatnonzero(~m[b]);I=ids(T)
 def folds():
  nums=[];work=[]
  for j in range(4):
   v=np.arange(64)//16==j;X=Y[~v];M,A,B,D,u,Q,U,R=build(X,C,T)
   S=ids(A);x=Y[v][:,S]-U;z=x@Q;d=z@D;y=Y[v][:,I]
   nums.append([np.mean(d*(y-R-z@B)),np.mean(d*d)])
   work.append((X,S,U,R,B,Q,x,z,y))
  a,r=np.sum(nums,0)
  return np.clip(a/max(1.e-16,r),0.,1.),work
 (t,work),vt=measure(folds)
 (M,A,B,D,u,Q,U,R),ft=measure(lambda:build(Y,C,T),3)
 S=ids(A);y=Z[:,I];z=Z[:,S]
 # Cross-check the lifted conditional normal equations in the raw count basis.
 H=block_diag(*M['H'][T]);P0=block_diag(*M['B'])@block_diag(*M['H']).T
 X=Y-Y.mean(0);W=X.T@X/len(X);E=W-P0@W@P0.T;E-=block_diag(*diagblock(E,32,10))
 K=M['L']+t*E;G=Q.T@K[np.ix_(S,S)]@Q
 gap=max(abs(D@H).max(),abs(np.linalg.solve(G,Q.T@K[np.ix_(S,I)])-B-t*D).max(),abs(Q.T@E[np.ix_(S,S)]@Q).max())
 assert gap<1.e-8
 rows=[]
 for mode in ['split','counts','ridge_count','ridge_raw']:
  comp=mode!='ridge_raw';extra=0.;idx=-1
  if mode=='split':L=B
  elif mode=='counts':L=B+t*D
  else:
   def tune():
    score=0.
    for X0,S0,U0,R0,B0,Q0,x0,z0,y0 in work:
     V=ridge(X0,S0,I,U0,R0,B0,Q0,comp)
     score=score+np.mean((((z0 if comp else x0)@V+R0).clip(0,1)-y0)**2,axis=(1,2))
    j=score.argmin();return j,ridge(Y,S,I,U,R,B,Q,comp)[j].copy()
   (idx,L),extra=measure(tune)
  h=R-(u if comp else U)@L
  def fn(x):
   F=counts(x.reshape(-1,8,10),np.arange(8)) if comp else x
   return (F@L+h).clip(0,1)
  p,bt=measure(lambda:fn(z),9);_,ts=measure(lambda:fn(z[:1]),23)
  rows.append(dict(tag=tag,rep=b,method=mode,t=t,j=idx,brier=np.mean((p-y)**2),gap=gap,inputs=len(L),cache=L.nbytes+h.nbytes,fit_s=ft,fold_s=vt,extra_s=extra,single_s=ts,batch_s=bt))
 return rows
if __name__=='__main__':
 sets={}
 for tag,path,k in [('mg',gc.P/'mg-','Y'),('lm',P/'lm-','X')]:
  with np.load(str(path)+'train.npz')as f:Y=f[k].astype(float);m=f['mask']
  with np.load(str(path)+'test.npz')as f:Z=f[k].astype(float);assert np.array_equal(m,f['mask'])
  sets[tag]=Y.reshape(-1,64,320),Z.reshape(len(Y),-1,320),m
 collect('counts',[(tag,b)for tag,(Y,Z,m)in sets.items()for b in range(len(Y))],run)
