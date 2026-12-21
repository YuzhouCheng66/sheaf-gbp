"""Native end-to-end propagation with independently checked FP64 outputs."""
from twigbench import *
import ctypes as ct,glob
lib=ct.CDLL(sys.argv[1])
fn=lib.clocked;fn.restype=ct.c_double
fn.argtypes=[ct.c_int]*4+[ct.c_void_p]*6
def timed(n,S,x,b,ops,exact):
 m=len(S)
 hdr=np.array([op[0]for op in ops],np.int32)
 idx=np.concatenate([np.ravel(v)for op in ops for v in op[1]]).astype('i4')
 val=np.concatenate([b]+[np.ravel(v)for op in ops for v in op[2]]).astype(float)
 batch=np.ascontiguousarray(x[:32].T,dtype='d');out=np.zeros_like(batch)
 scratch=np.zeros((2*n+max(n,hdr[:,1].max()),32))
 refs=(hdr,idx,val,batch,out,scratch)
 ptr=[a.ctypes.data for a in refs]
 def invoke(reps):return fn(reps,n,m,len(ops),*ptr)
 invoke(1)
 err=np.max(abs(out.T-exact[:32]))
 assert err<1e-5,(err,np.max(abs(exact)))
 it=max(2,min(800,int(4000/(32*max(invoke(2),.001)))))
 a=[invoke(it) for _ in range(9)]
 return dict(native_us=np.median(a),min_us=min(a),p90_us=np.quantile(a,.90),buffer=scratch.nbytes,stat=idx.nbytes+val.nbytes,err=err,it=it)
def treeplan(a,u,S,T,c,E=None):
 n=len(a);order,p=csgraph.breadth_first_order(csr_matrix(a),0,directed=False)
 i=order[1:];j=p[i];q=1+u*a.sum(1)
 for s,t in zip(i[::-1],j[::-1]):q[t]-=u*u/q[s]
 ix=[S,T,i,j];val=[u/q,1./q,c];k=0
 if E is not None:
  k=len(E);s,t=E.T
  U=np.sqrt(u)*(np.eye(n)[:,s]-np.eye(n)[:,t])
  V=two_pass(a,u,np.arange(n))(U.T)
  M=solve(np.eye(k)+U.T@V,V[T].T,assume_a='pos').T*np.sqrt(u)
  ix.extend([s,t]);val.append(-c[:,None]*M)
 return (0,n-1,0,k),ix,val
def loopy(a,u,S,T,steps,c):
 e=edges(a);i,j=np.r_[e,e[:,::-1]].T
 v=np.zeros(len(i));w=[];d=1+u*a.sum(1)
 for _ in range(steps):
  q=d-u*np.bincount(j,weights=v,minlength=len(a))
  v=u/(q[i]+u*np.roll(v,len(e)));w.append(v)
 q=d-u*np.bincount(j,weights=v,minlength=len(a))
 return (1,len(i),steps,0),[S,T,i,j],[np.array(w),c/q[T]]
def trial(tag,seed,src):
 a,S,T,data,D,sd,_=gen(tag,seed);X,Y,V,W,Z,U=data
 gs,tm,pairs,ordr,tc=design(a,S,T,data,seed)
 n=len(a);m=len(S);rows=[];parts={}
 def write(k,b,F,ops):
  ref=src[k];exact=Z@F.T+b
  assert abs(float(ref['mse'])-np.mean((U-exact)**2))<1e-6,(k,ref['mse'],np.mean((U-exact)**2))
  timing=timed(n,S,Z,b,ops,exact)
  rows.append(dict(task=tag,seed=seed,name=k,mse=ref['mse'],**timing))
 for name,g in gs.items():
  k='gbp_'+name;u=float(src[k]['lam']);H=oracle(g,u,S,T)
  _,F,b,c=localfit(H,data)
  if g.sum()==2*n-2:op=treeplan(g,u,S,T,c)
  else:op=loopy(g,u,S,T,int(src[k]['rounds']),c)
  parts[name]=(op,F,b,u,c)
  write(k,b,F,[op])
  k='walk_'+name
  if k not in src:continue
  z=matseries(g,S,T,D)(np.eye(m))
  v,F,b,c,_=mixfit(z,data)
  e=edges(g);i,j=np.r_[e,e[:,::-1]].T
  write(k,b,F,[((2,len(i),D,0),[S,T,i,j],[1./g.sum(1),c])])
 for fam in ['task','base']:
  ns=[fam+(str(i) if fam=='task'or i>1 else '')for i in range(1,5)]
  v,F,b,c,_=mixfit(np.array([parts[l][1]for l in ns]),data)
  write('stack4_'+fam,b,F,[treeplan(gs[l],parts[l][3],S,T,parts[l][4]*c[i])for i,l in enumerate(ns)])
 for j in [1,m//4,m]:
  k='chord_'+str(j);u=float(src[k]['lam'])
  H=chord(gs['base'],u,S,T,pairs[:j])(np.eye(m)).T
  _,F,b,c=localfit(H,data)
  write(k,b,F,[treeplan(gs['base'],u,S,T,c,pairs[:j])])
 for j in [1,4,m]:
  k='dense_direct' if j==m else 'ridge'+str(j)+'_direct'
  ids=ordr[:,:j]
  if j<m:_,F,b,co,_=mixfit(np.eye(m)[ids].transpose(1,0,2),data)
  else:_,F,b,co,_=lin(np.eye(m),data)
  co=np.take_along_axis(F,ids,axis=1)
  write(k,b,F,[((3,0,0,j),[ids],[co])])
 return rows

if __name__=='__main__':
 from collections import defaultdict
 source=defaultdict(dict)
 for f in glob.glob('results/shift/twig-fit[0-7].csv'):
  for r in csv.DictReader(open(f)):source[r['task'],int(r['seed'])][r['method']+'_'+r['graph']]=r
 rows=[]
 for tag in ['pair4','mix4','avg4','p04','p08']:
  for s in seeds[:3]:
   rows+=trial(tag,s,source[tag,s])
   print(tag,s,len(rows),flush=True)
 save('speed',rows)
