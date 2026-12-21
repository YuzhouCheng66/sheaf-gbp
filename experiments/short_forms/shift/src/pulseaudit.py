"""Post-lock attribution, same conditional means, and independent build clocks."""
from pulsesc import report
from pulsefixed import *
def run(tag,b,n):
 Y,h=query(tag,b,n);M,A,p=getfit(Y,h);Z=test(tag,b);y=Z[:,p['I']]
 L=direct(M['mu'],M['L'],h['d'])
 D,g=gc.greedy(L,h['C'],h['T'],h['k'])
 B,f=gc.greedy(M,h['C'],h['T'],h['k'])
 W,t=affine(L,h,A)
 def gains(X,path):
  r=X['r'];C=h['C'];S=X['C'];R=gc.ht(X,h['T']);out=[]
  for i,a in enumerate(path):
   V=ids(path[:i],r)
   for x in C:
    if x in path[:i]:continue
    U=ids([x],r)
    H=S[np.ix_(U,U)];G=R[U]
    if i:
     F=S[np.ix_(U,V)];T=np.linalg.solve(S[np.ix_(V,V)],F.T).T
     H=H-T@F.T;G=G-T@R[V]
    out.append(float((G*np.linalg.solve(H,G)).sum()))
  return np.array(out)
 gap=max(abs(p['B']-W).max(),abs(p['t']-t).max(),*[abs(gains(M,X)-gains(L,X)).max() for X in (B,D)])
 assert np.array_equal(A,B) and gap<1.e-8,(tag,b,gap,B,D,g,f)
 out=[];base=dict(tag=tag,rep=b,n=n,match=gap,tied=int(not np.array_equal(B,D)),gaindiff=abs(g-f).max())
 for m in np.random.default_rng(9231+b).permutation(['split','nodom','full','pool','first','nocross','dense','oas','direct']):
  k={'nodom':'split','direct':'split'}.get(m,m);hh=dict(h,dom=np.zeros_like(h['dom']))if m=='nodom'else h
  def build():
   X=model(Y,hh,k)
   if m in ('direct','full'):X=direct(X['mu'],X['L'],h['d'])
   Q=select(X,h);W,t=affine(X,h,Q)
   return X,Q,W,t
  (R,Q,W,t),secs=measure(build,5)
  enc='raw' if m in ('dense','full','direct')else 'signed' if m=='first' else 'counts'
  for pol,J,(w,v) in [('own',Q,(W,t)),('same',A,affine(R,h,A))]:
   out.append(report(base,m,J,w,v,enc,secs,np.ascontiguousarray(Z[:,ids(J,h['d'])]),y,h,'',pol))
 return out
if __name__=='__main__':launch('extra',run)
