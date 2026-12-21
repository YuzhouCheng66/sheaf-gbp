from kelpalign import *
from kelpruns import test_graph
from kelpsoft import bench
import sys
def panels():
 judges=[read(r)for r in info("verdict")[:16]]
 keys=[ident(r)for r in judges[0]];cnt=Counter(k[1]for k in keys)
 alt={k[1]:k for k in keys if cnt[k[1]]==1}
 table=[{ident(r):float(r['nv_accuracy'])if r.get('nv_accuracy')is not None else np.nan for r in col}for col in judges]
 assert len(set(keys))==len(keys)and all(set(keys)<=set(h)for h in table)
 d={}
 for z in info('human'):
  for r in read(z):
   k=tuple(r.get(t)for t in ('question','gen_answer','gt_answer'))
   if not k[0]:
    if k[1]not in alt:continue
    k=alt[k[1]]
   domain=r['dataset_name']if 'annotations'not in r else 'rated'
   y=np.mean([float(b['score'])for b in r['annotations']])if domain=='rated'else -1.
   x=np.array([h[k]for h in table])
   assert np.all((0<=x)&(x<=1)|np.isnan(x))
   g=hashlib.sha256(' '.join(k[0].lower().split()).encode()).hexdigest()
   d.setdefault(domain,[]).append((2*x-1,2*y-1,g))
 out={}
 for k,z in d.items():
  X,y,G=map(np.asarray,zip(*z));ok=np.isfinite(X).all(1)
  out[k]=(np.nan_to_num(X),y,G,ok)
 return out
def bundle(data,domain,complete=False):
 main=['squad','hotpotqa','enterprise_rag_benchmark','techqa']
 S=[t for t in main if t!=domain]
 x,y,g,c=[np.concatenate(k)for k in zip(*(data[t]for t in S))]
 X,Y,G,ok=data[domain]
 keep=~np.isin(g,G)
 if complete:keep&=c
 else:ok=np.ones(len(G),dtype=bool)
 assert keep.any()and ok.any()and not set(g[keep])&set(G[ok])
 return (x[keep],None,g[keep],None),(X[ok],Y[ok]if domain=='rated'else None,G[ok],None)
if __name__=='__main__':
 i,n=map(int,sys.argv[1:3]);d=panels();out=[];params=[]
 for j,k in enumerate(sorted(d)):
  if j%n!=i:continue
  print(k,len(d[k][0]),d[k][-1].sum(),flush=True)
  for complete in [False,True]:
   z,l=test_graph('nv',k,bundle(d,k,complete),'complete'if complete else 'mean',detail=True)
   out.extend(z);params.extend(l)
 if i==0:
  x,y,g,_=d['rated'];cut=np.array([int(v[:8],16)%2==0 for v in g])
  dat=[(x[m,:6],y[m],g[m],None)for m in [cut,~cut]]
  put('rated0',list(bench('nvidia','nvidia',dat)))
 put('nv'+str(i),out);put('params'+str(i),params)
