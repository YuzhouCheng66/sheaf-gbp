from kelpstrict import *
def hashq(q):return hashlib.sha256(' '.join(q.lower().split()).encode()).hexdigest()
def newdata(block,clean=False):
 first=info('verdict')[:16];further=info('reserve')
 catalog=[first,further[:16],further[16:32],further[32:],first+further][block]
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
 return dat, [(key[j][0],key[j][1],key[j][2])for j,y in stats['unused']],[(key[j][0],key[j][1],key[j][2])for j,y in stats['rated']]

from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.special import expit
import time
def study(i):
 block=i%5;data,source,held=newdata(block)
 (x,_,_,_),(X,_,g,_)=bundle(data,'unused')
 H,Y,G,_=data['rated']
 assert not set(g)&set(G)
 assert len(source)==len(X) and len(held)==len(H)
 def docs(z):return [' '.join(str(o) for o in v)for v in z]
 vector=TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True,max_features=30000)
 X0=vector.fit_transform(docs(source));H0=vector.transform(docs(held))
 K=(X0@X0.T).toarray();K1=(H0@X0.T).toarray()
 idx=np.argsort(-K1,axis=1,kind='stable')[:,:32];weights=np.zeros_like(K1)
 np.put_along_axis(weights,idx,np.exp(np.take_along_axis(K1,idx,axis=1)*10),axis=1)
 weights/=weights.sum(1,keepdims=True)
 assert abs(weights.sum(1)-1).max()<1.e-12
 y=(Y+1.)*.5;ref=(H.mean(1)+1.)*.5
 label=(X.mean(1)+1.)*.5
 base=weights@label
 rows=[]
 def logistic(soft):
  # minimize summed cross entropy + 0.5 ||weights||^2 with full batch steps.
  gram=K+.01;cross=K1+.01
  step=1/(1+gram.sum(1).max()/4)
  coeff=np.zeros_like(soft)
  for k in range(90):
   coeff-=step*(coeff+expit(gram@coeff)-soft)
  return expit(cross@coeff)
 lr=logistic(label)
 def run(T,seed):
  x0=x if T==len(x)else x[np.random.default_rng(82671+seed).permutation(len(x))[:T]]
  d=Design(x0)
  mean=(X[:,d.ij].mean(2)+1)*.5
  t=time.perf_counter()
  mat=d.assign(d.local.sum((1,2))*.25+(d.m[d.ij].mean(1)-d.m.mean())**2)
  mt=1000*(time.perf_counter()-t)
  p,V,meta=bounded(d,x0,X,4)
  # on the bounded schedule, free intercept affine BLUE, ridge regression to the committee and clipped ridge
  beta=d.value(p)[2]
  aff=(1.+d.m.mean()+np.einsum('nei,ei->ne',(X-d.m)[:,d.ij],beta))*.5
  A=(x0-d.m)[:,d.ij]
  reg=np.linalg.solve(np.einsum('nei,nej->eij',A,A)+np.eye(2),np.einsum('nei,n->ei',A,x0.mean(1)-d.m.mean()))
  proxy=(1.+d.m.mean()+np.einsum('nei,ei->ne',(X-d.m)[:,d.ij],reg))*.5
  us=np.random.default_rng(127223).uniform(size=(len(X),128))
  def add(model,prob,z):
   dev=z-label[:,None];bias=dev@prob;var=np.maximum(0.,(dev**2)@prob-bias**2)
   if model in ['mean','match','same','joint','affine']:assert abs(bias).max()<1.e-7
   bad=((z < -1.e-8)|(z>1.+1.e-8)).mean(0)@prob
   if model in ['mean','match','same','joint','clipped']:assert bad==0
   pred=base+weights@bias;sv=(weights**2)@var
   def loss(r):return (sv+(pred-r)**2).mean()
   vals=dict(logfull=-1,logpanel=-1,loghuman=-1,sefull=-1)
   if T==len(x)and bad==0 and model!='proxy':
    h=np.cumsum(prob);h[-1]=1.
    draws=z[np.arange(len(X))[:,None],np.searchsorted(h,us)]
    P=logistic(draws);L=((P-lr[:,None])**2).mean(0)
    vals.update(logfull=L.mean(),sefull=L.std(ddof=1)/len(L)**.5,logpanel=((P-ref[:,None])**2).mean(),loghuman=((P-y[:,None])**2).mean())
   rows.append(dict(block=block,n=d.n,T=T,seed=seed,N=len(X),eval=len(y),model=model,label=(var+bias**2).mean(),invalid=bad,maxbias=max(abs(bias)),student=loss(base),panel=loss(ref),human=loss(y),var=sv.mean(),exactpanel=((base-ref)**2).mean(),exacthuman=((base-y)**2).mean(),lrpanel=((lr-ref)**2).mean(),lrhuman=((lr-y)**2).mean(),matchms=mt,jointms=meta['fitms'],mix=meta['mix'],bias=meta['maxbias'],**vals))
  add('mean',d.u,mean);add('match',mat,mean);add('same',p,mean);add('joint',p,(1+V)*.5)
  add('affine',p,aff);add('proxy',p,proxy);add('clipped',p,np.clip(proxy,0,1))
  print(i,T,seed,meta['fitms'],flush=True)
 for j,(T,seed)in enumerate([(t,s)for t in [32,128,512]for s in range(3)]+[(len(x),0)]):
  if j%2==i//5:run(T,seed)
 put('student'+str(i),rows)
if __name__=='__main__':study(int(sys.argv[1]))
