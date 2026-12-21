from kelpstrict import *
def hashq(q):return hashlib.sha256(' '.join(q.lower().split()).encode()).hexdigest()
def newdata(block,clean=False):
 first=info('verdict')[:16];further=info('reserve')
 catalog=[first,further[:16],further[16:32],further[32:]][block]
 key=[ident(r)for r in read(first[0])];cnt=Counter(k[1]for k in key)
 alt={k[1]:k for k in key if cnt[k[1]]==1}
 inv={k:i for i,k in enumerate(key)}
 vals=[];audit=[]
 for r in catalog:
  l=read(r);z={ident(a):a.get('nv_accuracy')for a in l}
  assert len(z)==len(l)
  v=np.array([z.get(k)for k in key],dtype=float)
  miss=sum(k not in z for k in key)
  good=np.isfinite(v)&(v>=0)&(v<=1)
  audit.append(dict(block=block,file=r['file'],rows=len(z),missing=miss,invalid=int((~good).sum())-miss,ok=int(good.sum())))
  vals.append(np.where(good,2*v-1,np.nan))
 X=np.stack(vals,1);complete=np.isfinite(X).all(1)
 G=np.array([hashq(k[0])for k in key])
 earmark=set();questions=set()
 stats={}
 for r in info('human'):
  for z in read(r):
   earmark.add(z['gen_answer'])
   k=tuple(z.get(t)for t in ('question','gen_answer','gt_answer'))
   if not k[0]:
    if k[1]not in alt:continue
    k=alt[k[1]]
   j=inv[k];questions.add(G[j])
   domain=z['dataset_name']if 'annotations'not in z else 'rated'
   y=np.mean([float(a['score'])for a in z['annotations']])*2-1 if domain=='rated'else -3.
   stats.setdefault(domain,[]).append((j,y))
 reserved=[(i,-3.)for i,k in enumerate(key)if k[1]not in earmark and G[i]not in questions]
 assert len(reserved)>0
 stats['unused']=reserved
 dat={}
 for domain,pairs in stats.items():
  J=np.array([j for j,y in pairs]);Y=np.array([y for j,y in pairs])
  dat[domain]=(np.nan_to_num(X[J]),Y,G[J],complete[J])
 return dat,audit
def run(b):
 data,audit=newdata(b);result=[]
 for k in sorted(data):
  for clean in [False,True]:
   if clean and not data[k][-1].any():continue
   d=bundle(data,k,clean)
   if not len(d[0][0]):continue
   r,u=correction(dict(block=b,domain=k,condition='valid'if clean else 'all'),d,4,full=not clean)
   result.extend(r)
   if k=='unused' and not clean:
    put('boot'+str(b),[dict(i=i,**dict(zip([v['method']for v in r],y)))for i,y in enumerate(u)])
   print(b,k,clean,len(d[0][0]),len(d[1][0]),flush=True)
 put('hold'+str(b),result);put('record'+str(b),audit)
if __name__=='__main__':
 i,n=map(int,sys.argv[1:3]);run(i)
