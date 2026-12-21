from aspenfactor import *
def source(j):
 if j<27:return restorew(j)
 return getpanel(1,j-27)[1:]
def savebank(j):
 t,x,d=source(j);L=[]
 for tape in range(16 if j<27 else 64):
  g=np.random.default_rng((9100000+j*1000 if j<27 else 32000000+(j-27)*1000)+tape)
  f=g.permutation(len(x))[:1024];u=g.random((len(f),1));mu=scores2(x[f],d,len(f),u)
  L.append(layers(mu,d))
 np.save(Path(os.environ['TMPDIR'])/('same%d.npy'%j),np.array(L))
def first(c):
 z=0.
 for i in range(len(c)):
  for j in range(i):
   p=np.array([1.])
   for k,a in enumerate(c):
    if k not in (i,j):p=np.convolve(p,[1-a,a])
   z+=(c[i]-c[j])**2*np.sum(p/np.arange(1,len(p)+1))
 return z/(4*len(c))
def test(j):
 t,X,d=source(j);N=len(X);I=sets(12).astype(np.int32);arm=np.empty(N,np.int32);y=np.empty(N)
 R,ref=reference(X,d);r=((X[:,I[:,0]]-X[:,I[:,1]])**2).mean(0)
 ok=d>0;A=incidence(I[ok]);xi=r[ok]-A@np.linalg.lstsq(A,r[ok],rcond=None)[0];V=d[ok]@(xi*xi)
 out=[];J=range(27)if j<27 else range(27,36)
 names=WT if j<27 else WT+[x['task']for x in setsnew()[0]]
 B={k:np.load(Path(os.environ['TMPDIR'])/('same%d.npy'%k))for k in J if k!=j}
 for tape in range(16 if j<27 else 64):
  seed=(9200000+j*1000 if j<27 else 38000000+(j-27)*1000)+tape
  f=factor(np.random.default_rng(seed+30000000))
  for law in ['iid','shuffle']:
   gen=np.random.default_rng(seed)
   ix=gen.permutation(N)if law=='shuffle'else gen.integers(0,N,N)
   x=np.ascontiguousarray(X[ix]);u=gen.uniform(size=(N,3));order=gen.permutation(8).astype(np.int32)
   cost=R[ix]if law=='shuffle'else np.broadcast_to(R.mean(0),(N,len(d)));base=cost@d
   for k in [-1]+list(B):
    Q=f if k<0 else B[k][tape];diff=base[:,None]-cost@Q.T
    c=Q@r;g=first(c);v=c.var()
    rep=np.r_[c[0],np.repeat(c[1:].mean(),7)]
    x0=first(rep)
    assert g+1e-10>=x0 and v<=V+1e-10
    common=dict(group='wild'if j<27 else'nine',task=t,source=names[k]if k>=0 else 'cold',draw=tape,stream=law,N=N,base=ref['base'],first=g,repeat=x0,var=v,V=V)
    for mode,name in [(0,'moss'),(1,'ucb'),(3,'greedy'),(4,'commit'),(8,'ts')]:
     if mode==8:sec=beta_ts()(x,N,I,len(d),Q,8,u,seed+100000*k,arm)
     else:sec=lib().play(x,N,12,I,len(d),Q,8,u,order,mode,max(1,N//40),arm,y)
     assert sec>=0
     out.append(dict(**common,method=name,gain=diff[np.arange(N),arm].mean(),sec=sec))
 print(j,'ok',flush=True)
 return out
if __name__=='__main__':
 i,n=map(int,sys.argv[1:3])
 if sys.argv[3]=='fit':
  for j in range(i,36,n):savebank(j)
 else:putrows('same'+str(i),[r for j in range(i,36,n)for r in test(j)])
