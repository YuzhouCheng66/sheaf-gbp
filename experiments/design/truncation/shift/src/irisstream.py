from irisonline import *
def one(desc,s,u,t,y,z,v,order):
 a=dec(order[s[:,0]],y);w=order[t[:,0]]
 n,d=v.shape
 rng=np.random.default_rng(int(desc['seed'])+9823011)
 K=rng.integers(1,4,(12,n),dtype=np.int32);out=np.zeros((n,d))
 for condition,idx in [('time',np.arange(n)),('shuffle',rng.permutation(n))]:
  words=w[idx].astype(np.int32)+8;V=v[idx]
  nodes=words[None,:]>>(3-K);score=np.zeros((9,12,3));tm=np.zeros((9,12))
  for r in range(12):
   for j in rng.permutation(9):
    start=time.perf_counter()
    assert lib.replay(j,d,n,ptr(a),ptr(K[r]),ptr(nodes[r]),ptr(out))==0
    tm[j,r]=(time.perf_counter()-start)*1e6/n
    if j==1 and r==0:assert abs(out-tree(lib,a,nodes[r],K[r],np.ones(3)/3,16.)).max()<1e-9
    score[j,r]=np.bincount(K[r],((out-V)**2).sum(1),minlength=4)[1:]/n
  for j,name in enumerate(['frozen','gbp','gbp32','complete32','complete128','fast','mix','teacher','teacherfast']):
   delta=score[0]-score[j]
   yield dict(**desc,condition=condition,method=name,real=score[j].sum(1).mean(),saved=delta.sum(1).mean(),sd=delta.sum(1).std(ddof=1),us=np.median(tm[j]),w1=delta[:,0].mean()*3,w2=delta[:,1].mean()*3,w3=delta[:,2].mean()*3)
if __name__=='__main__':
 j,n=map(int,sys.argv[1:3]);lib=loads(sys.argv[3])
 lib.replay.argtypes=[ct.c_int]*3+[ct.c_void_p]*4
 puti('stream'+str(j),[r for batch in feed(j,n,['added','road'])for r in one(*batch)])
