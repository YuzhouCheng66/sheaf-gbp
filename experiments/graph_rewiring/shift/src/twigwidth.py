"""Control: no new links, r-dimensional partial sums, OLS or ridge reduced rank."""
from twigmasks import *
def routing(a,S,T):
 d=csgraph.shortest_path(csr_matrix(a),unweighted=True)
 distance=d[:,S].max(1)+d[:,T].max(1)
 center=distance.argmin()
 perm,p=csgraph.breadth_first_order(csr_matrix(a),int(center),directed=False)
 def needed(points):
  mask=np.zeros(len(a),bool);mask[points]=True
  ans=[]
  for i in reversed(perm[1:]):
   if mask[i]:mask[p[i]]=True;ans.append((int(i),int(p[i])))
  return ans
 up,down=needed(S),needed(T)
 return int(center),int(distance.min()),up,down[::-1]
def rrr(data,r):
 X,Y,V,W,Z,U=data;mx=X.mean(0);my=Y.mean(0)
 xx=X-mx;yy=Y-my
 C=xx.T@xx/len(X);B=xx.T@yy/len(X)
 win=None
 for lam in (0.,1.e-5,.001,.01,.1,1.,10.):
  M=np.linalg.lstsq(C,B,rcond=1.e-10)[0] if lam==0 else np.linalg.solve(C+lam*np.eye(len(C)),B)
  q=np.linalg.eigh(B.T@M)[1][:,-r:]
  A=M@q;g=q.T;offset=my-mx@A@g
  v=np.mean((V@A@g+offset-W)**2)
  if win is None or v<win[0]:win=(v,A,g,offset,lam)
 return win
def run(tag,seed):
 a,S,T,data,D,sd,nodes=gen(tag,seed);n=len(a);m=len(S)
 X,Y,V,W,Z,U=data
 st=clock();root,L,up,down=routing(a,S,T);gt=clock()-st
 if tag.startswith('pair'):assert L==D
 teacher=np.linalg.lstsq(X,Y,rcond=None)[0] if tag not in ('p04','p08') else None
 rows=[]
 for r in (1,2,4,8,16,32):
  if r>m:continue
  st=clock();v,A,g,b,l=rrr(data,r);timefit=clock()-st
  def passage(B):
   # One vector of r numbers per active directed edge. No rewire.
   f=np.zeros((n,len(B),r))
   f[S]=B.T[:,:,None]*A[:,None,:]
   for i,j in up:f[j]+=f[i]
   for i,j in down:f[i]=f[j]
   return np.einsum('tbr,rt->bt',f[T],g)+b
  y=passage(Z[:32]);F=A@g
  assert np.allclose(Z[:32]@F+b,y,atol=1e-9)
  us=timing(passage,Z)
  z=dict(task=tag,seed=seed,method='route',graph=str(r),r=r,xrank=np.linalg.matrix_rank(X-X.mean(0)),frozen=(X.std(0)<1e-12).sum(),root=root,steps=L,serial=L+r-1,
         msg=r*(len(up)+len(down)),hops=r*(len(up)+len(down)),fit_s=timefit,graph_s=gt,
         us=us,bytes=8*m*(2*r+1),valid=v,reg=l,cache_us=timing(lambda x:x@F+b,Z,25),
         **scores(tag,U,Z@F+b,sd),**capacity(F))
  if teacher is not None:
   z['pop']=np.linalg.norm(teacher-F)**2/m+np.mean(b*b)
   if tag.startswith('pair'):assert z['pop']>=1.-r/m-1.e-7
  rows.append(z)
 return rows
if __name__=='__main__':
 group,i,size=sys.argv[1:]
 todos=[(t,s)for t in cases()for s in seeds]+[(t,s+r)for s in range(91700,91712)for r in (0,100000) for t in ('p04','p08')]
 rows=[]
 for t,s in todos[int(i)::int(size)]:rows+=run(t,s)
 save(group+i,rows)
