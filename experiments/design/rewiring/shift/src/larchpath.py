from larchrate import *
WT=["aime","arc_challenge","arc_easy","bigcodebench","boolq","chembench","commonsense_qa","finance_fundamentals","gsm8k","hellaswag","ifeval","math","medqa","mmlu","musr","piqa","pre_flight","squad","truthfulqa","winogrande"]
WT+=["bbeh","bbh","drop","gsm_symbolic","mmlu_pro","paws","race_h"]
WN=["claude-3-haiku","claude-3-sonnet","claude-3.5-haiku","claude-3.5-sonnet","llama-3.2-1b","llama-3.2-3b","llama-3.1-8b","llama-3.1-70b","Qwen/Qwen1.5-4B-Chat","Qwen/Qwen1.5-7B-Chat","Qwen/Qwen1.5-14B-Chat","Qwen/Qwen1.5-32B-Chat"]
def extra(k):
 import pyarrow.parquet as pq
 j=k;task=WT[j];p=checked(6,'data.parquet')
 data=defaultdict(dict);bad=set()
 for batch in pq.ParquetFile(p).iter_batches(batch_size=65536,columns=['task','subtask','item_id','model','score','input_tokens','output_tokens']):
  if task not in batch.column('task').unique().to_pylist():continue
  import pyarrow.compute as pc
  for r in batch.filter(pc.equal(batch.column('task'),task)).to_pylist():
   if r['model']not in WN:continue
   key=(r['subtask'],r['item_id']);a=WN.index(r['model'])
   if a in data[key] or r['score']not in (0,1):bad.add(key)
   data[key][a]=(r['score'],(r['input_tokens']or 0)+(r['output_tokens']or 0))
 L=[[v[a]for a in range(12)]for key,v in data.items()if key not in bad and len(v)==12]
 assert len(L)>0,(task,len(data),len(bad))
 x=np.asarray(L,float)
 I=sets(12)//4;mask=(I[:,0]!=I[:,1]).astype(float)
 return dict(j=k,k=k,task=task,panel=0,source='wild',total=len(data),tokens=x[:,:,1].mean()*2),np.ascontiguousarray(x[:,:,0]),mask/mask.sum()
from scipy.optimize import linprog
def run(j):
 info,X,d=extra(j);N=len(X);H=min(N//4,1024);M=N-H
 if N<16:return []
 I=sets(12);R,refs=reference(X,d);rows=[]
 active=d>0;A=incidence(I[active]).T;p=d[active];m=len(p);W=A*p;L=W@A.T
 tm=perf_counter();Y,it=grounded(L,A);J=np.diag(p)-W.T@(Y*p);compile=perf_counter()-tm
 B=np.diag(p)-W.T@np.linalg.solve(L,W)
 assert np.max(abs(B-J))<1e-11
 def push(x):
  h=J@x;g=B@x
  if np.max(abs(g))<1e-14:return d.copy(),0.
  q=d.copy();u=-min(h/p);v=-min(g/p)
  q[active]+=.99*h/u
  return q,abs(.99*h/u-.99*g/v).max()
 for tape in range(64):
  seed=(8200000+j*1000)+tape
  gen=np.random.default_rng(seed);idx=gen.permutation(N);x=np.ascontiguousarray(X[idx]);U=gen.uniform(size=(N,3))
  e,r,y=draw2(d,U[:H,0],x[:H],I)
  count=np.bincount(e,minlength=len(d));tot=np.bincount(e,weights=r,minlength=len(d))
  mu=((tot+8*r.mean())/(count+8))[active]
  real=-4*R[idx[H:]].mean(0)
  cost=np.full(len(d),np.inf);cost[active]=-mu;raw=assign(cost)
  proposals={'assignment':raw}
  for cap in [2,3,4,6]:
   z=linprog(-mu,A_eq=A,b_eq=np.full(12,1/6),bounds=np.c_[np.zeros(m),cap*p],method='highs-ds',options={'threads':1})
   assert z.success
   q=d.copy();q[active]=np.maximum(z.x,0.)
   proposals['cap'+str(cap)]=q
  beta=min(1.,2/max(1.e-10,np.max(raw[active]/p)-1))
  proposals['mix3']=d+beta*(raw-d)
  for name,q in proposals.items():
   b,w=tangent(d,q)
   assert max(legal(X,v)for v in(q,b))<1.e-8
   delta=-4*(R[idx[H:]]@(q-b))
   direct=(1-w)*delta.sum()/(4*N)
   for rule,mode,c in [('bound',0,min(.5,np.sqrt((1/w-1)/M))),('equalC',0,min(.5,np.sqrt(2/M))),('fixed',2,.1),('slow',2,.01)]:
    path=np.empty((M,5))
    sec=call()(x[H:],M,12,I.astype(np.int32),len(d),q,b,U[H:],w,mode,c,r.mean(),path)
    assert sec>=0 and np.all(d[path[:,4].astype(int)]>0)
    gain=(path[:,0]-w)@delta/(4*N)
    rows.append(dict(j=j,task=info['task'],draw=tape,method=name,rule=rule,N=N,H=H,base=refs['base'],gain=gain,direct=direct,weight=w,rate=c))
 print(j,'ok',flush=True);return rows
if __name__=='__main__':
 i,n=map(int,sys.argv[1:]);save('path'+str(i),[r for j in range(i,27,n)for r in run(j)])
