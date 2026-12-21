from larchrate import *
WT=["aime","arc_challenge","arc_easy","bigcodebench","boolq","chembench","commonsense_qa","finance_fundamentals","gsm8k","hellaswag","ifeval","math","medqa","mmlu","musr","piqa","pre_flight","squad","truthfulqa","winogrande"]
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
 return dict(k=k,task=task,panel=0,source='wild',total=len(data),tokens=x[:,:,1].mean()*2),np.ascontiguousarray(x[:,:,0]),meta(12,2,'views')
def rate(j):
 info,X,d=extra(j);N=len(X);H=min(N//4,1024);M=N-H
 if N<16:return []
 info["j"]=j
 I=sets(12);R,refs=reference(X,d);rows=[]
 for law in ['shuffle','iid']:
  for tape in range(128):
   seed=(7100000+j*1000)+tape
   gen=np.random.default_rng(seed)
   idx=(gen.integers(0,N,N)if law=='iid'else gen.permutation(N)if law=='shuffle'else np.arange(N))
   x=np.ascontiguousarray(X[idx]);U=gen.uniform(size=(N,3));u=U[:,0]
   t=perf_counter();e,r,y=draw2(d,u[:H],x[:H],I)
   count=np.bincount(e,minlength=len(d));tot=np.bincount(e,weights=r,minlength=len(d))
   q=assign(np.where(d>0,-(tot+8*r.mean())/(count+8),np.inf));b,w=tangent(d,q)
   vv=np.bincount(e,weights=r*r,minlength=len(d))
   sv=(vv+8*(r*r).mean())/(count+8)
   a=min(.5,np.sqrt((1/w-1)/M))
   v=max(q@sv,b@sv,1.e-8);c=min(.5,np.sqrt((1/w-1)/(M*v)))
   base=r.mean();prep=perf_counter()-t
   Y=R[idx]if law!='iid'else np.broadcast_to(R.mean(0),R.shape)
   delta=-4*(Y[H:]@(q-b))
   meta0=dict(**info,stream=law,draw=tape,N=N,H=H,**refs,start=w,variance=v,prep=prep)
   for name,mode,rr in [('bound',0,a),('plug',0,c),('center',1,c),('fast',1,min(.5,3*c)),('posterior',2,.1)]:
    z=np.empty((M,5))
    sec=call()(x[H:],M,12,I.astype(np.int32),len(d),q,b,U[H:],w,mode,rr,base,z)
    assert sec>=0 and np.all(d[z[:,4].astype(int)]>0)
    gain=(z[:,0]-w)@delta/(4*N)
    rows.append(dict(**meta0,method=name,risk=refs['base']-gain,gain=gain,sec=sec,off=0,rate=rr,wt=z[:,0].mean()))
   for name,ww in [('frozen',1.),('half',.5*(1+w))]:
    gain=(ww-w)*delta.sum()/(4*N)
    rows.append(dict(**meta0,method=name,risk=refs['base']-gain,gain=gain,sec=-1,off=0,rate=0,wt=ww))
 print(j,WT[j],len(X),'done',flush=True)
 return rows
if __name__=='__main__':
 i,n=map(int,sys.argv[1:]);save('extra'+str(i),[r for j in range(i,20,n)for r in rate(j)])
