"""Upper and feasible bounds for an arbitrary binary joint question under ordered transmission."""
from fieldlib import *
idx=int(sys.argv[1]);P=Panel(idx);N=P.all;M=len(P.S)
F=P.metrics();fm=F.mean(2);S=fm.max(0);b=(S+S[::-1]).argmax()
pure=S[b]+S[N-b]
lo=pure;hi=pure;best=None;late=pure
def flag(G,H):
 # Optimize one packet with a k=1 group G and a k=6 group H
 A=G@G.T;B=H@H.T
 val,V=np.linalg.eigh(B);Q=V[:,-6:];top=val[-6:].sum()
 U=(V*np.maximum(0,val[-6]-val))@V.T
 bound=top+np.linalg.eigvalsh(A-U)[-1]
 def line(Q):
  v,W=np.linalg.eigh(Q.T@A@Q)
  return Q@W[:,-1],v[-1]+np.trace(Q.T@B@Q)
 x,t=line(Q);p=np.linalg.eigh(A)[1][:,-1]
 for z in [x,p]:
  for _ in range(40):
   a=A@z
   if z@a<1e-14:break
   q=np.linalg.eigh(B+np.outer(a,a)/(z@a))[1][:,-6:]
   u,h=line(q)
   if h>t:x,t,Q=u,h,q
   if abs(u@z)>1-1e-12:break
   z=u
 assert t<=bound+1e-10
 # price the forced line. Any PSD price is admissible. Use approximate KKT eigenbasis.
 if bound-t>1e-9:
  q=Q
  UU=np.eye(len(x))-q@q.T
  c=-UU@B@x
  for mu in np.linspace(val[-6],max(val[-6],np.linalg.eigvalsh(q.T@B@q+np.outer(q.T@x,x@q)) [0]),9):
   for beta in [0,.1,.3,.5,.75,1]:
    Z=UU@(mu*np.eye(len(x))-B)@UU+np.outer(x,c)+np.outer(c,x)+beta*mu*np.outer(x,x)
    d,W=np.linalg.eigh(Z);Z=(W*np.maximum(0,d))@W.T
    bound=min(bound,np.linalg.eigvalsh(A-Z)[-1]+np.linalg.eigvalsh(B+Z)[-6:].sum())
 assert bound>=t-1e-10
 return t,bound
@functools.lru_cache(None)
def calc(a,m,n):return flag(P.T[a][:,P.yc[m]]/np.sqrt(2*P.unit),P.T[a][:,P.yc[n]]/np.sqrt(2*P.unit))
todo=[]
for a in range(M):
 for b in range(a,M):
  v=(F[a]+F[b,::-1])/2
  u,w=v.max(0)
  late=max(late,u+w)
  if u+w<=pure+1e-12:continue
  for m in np.flatnonzero(v[:,0]+w>pure+1e-12):
   for n in np.flatnonzero(v[m,0]+v[:,1]>pure+1e-12):
    todo.append((v[m,0]+v[n,1],a,b,m,n))
used=0
for q,a,b,m,n in sorted(todo,reverse=True):
 if q<=lo+1e-12:break
 used+=1
 g,u=calc(a,m,n);h,v=calc(b,N-m,N-n)
 if g+h>lo:lo=g+h;best=(a,b,m,n)
 hi=max(hi,u+v)
print(idx,len(todo),used,pure,lo,hi,late,best,flush=True)
assert pure<=lo+1e-10 and lo<=hi+1e-10 and hi<=late+1e-10
table('flags'+str(idx),[dict(src=P.src,cond=P.cond,pairs=M,candidates=len(todo),searched=used,pure=pure,feasible=lo,upper=hi,late=late,best=best)])
