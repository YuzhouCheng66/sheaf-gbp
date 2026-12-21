"""Independent hindsight lower bound. The oracle is only an audit of frozen predictions."""
from branchbase import *
idx=int(sys.argv[1])
X,Y,x,y,meta=robot(idx%2)
if idx>=2:X=X[:,1::2];Y=Y[:,::2];x=x[:,1::2];y=y[:,::2]
q=x.reshape(len(x),-1);g=blocks(x.shape[1],3)
out=[]
for j,t in enumerate(g):
 other=np.delete(q,t,axis=1)
 A=np.column_stack((np.ones(len(q)),other))
 assert np.linalg.matrix_rank(A)==A.shape[1]
 U=np.linalg.qr(A,mode='reduced')[0]
 W=y-U@(U.T@y);D=q[:,t]-U@(U.T@q[:,t])
 assert np.linalg.matrix_rank(D)==3
 Z=np.linalg.qr(D,mode='reduced')[0];v=np.linalg.svd(Z.T@W,full_matrices=False)[0][:,:1]
 residual=W-(Z@v)@(v.T@Z.T@W)
 out.append(dict(leaf=j+1,lower=np.mean(residual**2)))
put('qr'+str(idx),out)
# Named comparison from the previous train-only fit, all channels shared until the root.
stats=[]
for z in [idx%2+4*(idx>=2),idx%2+4*(idx>=2)+2]:
 for r in csv.DictReader(open(res/('branch-models%d.csv'%z))):
  if r['name']=='early':
   bound=max(a['lower']for a in out)
   stats.append(dict(job=z,lower=bound,floatgap=bound-float(r['f64']),intgap=bound-float(r['int8'])))
put('confirm'+str(idx),stats)
