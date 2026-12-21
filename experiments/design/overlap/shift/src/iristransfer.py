from irisonline import *
from sklearn.linear_model import LogisticRegression
from branchbase import robot
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def samples(j,N):
 for ix,folder in enumerate(sorted(Path('private/jq/input').glob('*'))):
  if ix%N!=j:continue
  for split in range(20):
   f=folder/f'{split}.npz';g=Path('private/jq/truth')/folder.name/f'{split}.npz'
   with np.load(f)as r:
    k=int(r['K']);lab=r['G'][:100].astype(int);c=np.bincount(lab).argmax()
    x=(r['A'][:100]==c).astype(int);z=(r['E']==c).astype(int)
    y=(lab==c).astype(float)
   with np.load(g)as r:v=(r['G']==c).astype(float)
   yield 'judge',folder.name,split,x,z,y,v,k,sha(f),sha(g)
 if j in [0,1]:
  a,y,b,v,stat=robot(j)
  for h in range(7):
   L=np.arange(7)!=h
   beta=np.stack([np.linalg.lstsq(u,y[:,h],rcond=None)[0]for u in a[:,L,:].transpose(1,0,2)])
   fn=lambda A:((A[:,L,:]*beta).sum(2)>0).astype(int)
   yield 'robot','temporal'if j else 'official',h,fn(a),fn(b),y[:,h],v[:,h],0,sha(Path('private/branch/sarcos_inv.mat')),sha(Path('private/branch/sarcos_inv_test.mat'))
def measure(tag,task,seed,x,z,y,v,K,trainsha,testsha):
 def key(q):return q@(1<<np.arange(q.shape[1]-1,-1,-1))
 def gain(q):
  p=q.mean(0);h=q.T@(y-y.mean())/len(y);return h*h/np.maximum(p*(1-p),1e-20)
 top=np.argsort(-gain(x),kind='stable')[:6]
 x=x[:,top];z=z[:,top];assert x.shape[1]==6
 offset=y.mean()
 def fit(x,y):
  # Add a common translation for all designs to handle zero information in a split.
  L,D,I,S=coder(lib,x,(y-y.mean()+2)[:,None])
  return L,D.mean()-4,S[1].mean()-4
 now=time.perf_counter()
 L,dt,pt=fit(x,y);seconds=time.perf_counter()-now
 _,d,p=fit(z,v)
 Y=np.zeros((len(v),7));Y[:,0]=v-v.mean()+2
 packed=np.concatenate([markers(sufficient(1-z,Y),perm,relaybook('low')[0])for perm in P],axis=0)
 H=np.zeros((5145,3));C=np.zeros((5145,3),np.int32)
 assert lib.informed(ptr(packed),1,ptr(H),ptr(C))==0
 assert abs(H.max(0).mean()-4-d)<1e-8
 h=H.mean(1).max()-4
 desc=dict(tag=tag,task=task,seed=seed,K=K,fit=len(x),test=len(z),trainsha=trainsha,testsha=testsha,seconds=seconds,ideal=v.var()-d,source=d-h,ordercost=h-p,prior=np.mean((v-offset)**2))
 for code,X,Z in [('top',key(x[:,:3]),key(z[:,:3])),('joint',L[key(x)],L[key(z)])]:
  table=dec(X,(y-offset)[:,None])+offset
  a=dec(Z,v[:,None]);ix=np.stack([(8+Z)>>q for q in (2,1,0)],1)
  best=np.mean((a[ix,0]-v[:,None])**2)
  old=np.mean((table[ix,0]-v[:,None])**2)
  constrained=oracle(Z,v[:,None],table)
  losses=dict(table=[],shrink=[],affine=[],ridge=[],vote=[],logit=[])
  A=(X[:,None]>>np.arange(2,-1,-1))&1;B=(Z[:,None]>>np.arange(2,-1,-1))&1
  for k in range(1,4):
   i=(8+X)>>(3-k);q=(8+Z)>>(3-k);n=np.bincount(i,minlength=16)
   U=A[:,:k];V=B[:,:k];m=U.mean(0)
   pred={'table':table[q,0],'shrink':offset+(table[q,0]-offset)*n[q]/(n[q]+5)}
   for name,alpha in [('affine',0),('ridge',1.)]:
    fit=np.linalg.pinv((U-m).T@(U-m)+alpha*np.eye(k),rcond=1e-10)@((U-m).T@(y-offset))
    pred[name]=offset+(V-m)@fit
   if tag=='judge':
    if code=='top':pred['vote']=V.mean(1)
    pred['logit']=LogisticRegression(C=1.,max_iter=250).fit(U,y).predict_proba(V)[:,1]if y.std()>0 else np.full(len(V),offset)
   for name,r in pred.items():losses[name].append(np.mean((v-r)**2))
  assert abs(np.mean(losses['table'])-old)<1.e-7
  assert min(d-h,h-p,best-v.var()+p,constrained-best,old-constrained)>-1e-7
  yield dict(**desc,code=code,design=best-v.var()+p,locked=constrained-best,adapt=old-constrained,**{k:np.mean(w)if w else ''for k,w in losses.items()})
if __name__=='__main__':
 j,N=map(int,sys.argv[1:3]);lib=bind(sys.argv[3])
 puti('transfer'+str(j),[r for sample in samples(j,N)for r in measure(*sample)])
