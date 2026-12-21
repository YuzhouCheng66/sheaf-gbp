"""Upper and feasible bounds for an arbitrary binary joint question under ordered transmission."""
from fieldlib import *
idx=[1,3][int(sys.argv[1])];P=Panel(idx);N=P.all;M=len(P.S)

pure=0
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
 h=Q.T@x
 R=np.linalg.svd(h.reshape(1,-1),full_matrices=True)[2].T
 U=Q@R
 assert abs(abs(x@U[:,0])-1)<1e-7
 return U,t

import ast
record=next(csv.DictReader(open(res/('field-flags%d.csv'%idx))))
a,b,m,n=ast.literal_eval(record['best'])
test=list(P.tests());scores=[];total=0
for s,p,q in [(a,m,n),(b,N-m,N-n)]:
 U,t=flag(P.T[s][:,P.yc[p]]/np.sqrt(2*P.unit),P.T[s][:,P.yc[q]]/np.sqrt(2*P.unit))
 total+=t; E=P.H[s].T@U;c=P.xc[s]
 d=4*np.sqrt(P.w@(P.X[:,c]@E)**2)/127
 for k,mask in [(1,p),(6,q)]:
  y=P.yc[mask];O=U[:,:k].T@P.T[s][:,y]
  for src,uid,X,Y in test:
   z,clip=encode(X[:,c],E,d,k)
   ms=lambda a:np.mean((a-Y[:,y])**2)*len(y)/P.unit
   scores.append(dict(src=src,id=uid,k=k,pair=s,mask=mask,f64=ms(X[:,c]@E[:,:k]@O),int8=ms(z@O),clip=clip))
assert abs(total-float(record['feasible']))<1e-8
table('joint'+sys.argv[1],scores)
