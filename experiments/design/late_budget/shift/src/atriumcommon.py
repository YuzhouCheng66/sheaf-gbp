from atriumaff import *
from sklearn.linear_model import LogisticRegression
def simplex(X):
 v=-np.sort(-X,axis=-1)
 b=((np.cumsum(v,axis=-1)-1)/np.arange(1,X.shape[-1]+1)).max(axis=-1,keepdims=True)
 return np.maximum(0,X-b)
def common(desc,X,y,V,m,K,pairs):
 pri=np.bincount(y,minlength=K)/len(y)
 out={};info=dict(**desc);B=book(m).astype(int)
 for tag,mode in [('tab',raw_metrics),('aff',affine_metrics)]:
  base.metrics=mode
  Z=calc(X,y,m,K,pairs)
  if tag=='tab':D=Z[:,:2].max(0)
  if D.min()<1.e-12:
   ig=im=0
  else:
   ig=(Z[:,:2]/D).min(1).argmax();im=Z[:,:2].sum(1).argmax()
  for obj,idx in [('guard',ig),('mean',im)]:
   x=Z[idx];prefix=tag+'_'+obj
   info[prefix+'1']=x[0];info[prefix+'2']=x[1]
   if D.min()<1.e-12:
    for policy in (['aff','clip']if tag=='aff'else ['tab','tab5','log','logint','matchclip']):
     out[policy+'_'+obj]=[(1.,np.tile(pri,(2,len(V),1)))]
    continue
   _,_,pid,i,j,h=x;a,b=pairs[int(pid)];_,lut=parts[int(h)]
   def code(YY):return lut[2*B[int(i),YY[:,a]]+B[int(j),YY[:,b]]]
   src=code(X);dest=code(V);Zs={}
   for k in [1,0]:
    n=2 if k else 4
    T=np.bincount((src>>k)*K+y,minlength=n*K).reshape(n,K)
    A=np.column_stack([np.ones(n),np.arange(n)//2 if n==4 else np.arange(n),np.arange(n)%2])[:,:2 if k else 3]
    cnt=T.sum(1);d=np.sqrt(cnt[:,None])
    mu=T/np.maximum(1,cnt[:,None]);mu[cnt==0]=pri
    R=A@np.linalg.lstsq(d*A,d*mu,rcond=None)[0]
    M=mu if tag=='tab' else R
    g=1-pri@pri-np.mean(np.sum((M[src>>k]-np.eye(K)[y])**2,1))
    assert abs(g-x[1-k])<1e-8
    def push(policy,value):Zs.setdefault(policy+'_'+obj,[]).append(value[dest>>k])
    if tag=='aff':
     push('aff',R);push('clip',simplex(R))
    else:
     push('tab',mu);push('tab5',(T+5*pri)/(cnt[:,None]+5))
     push('matchclip',simplex(R))
     for policy in ['log','logint']:
      F=A[:,1:]
      if not k and policy=='logint':F=np.column_stack([F,F.prod(1)])
      if len(set(y))>1:
       mod=LogisticRegression(C=1.,max_iter=200).fit(F[src>>k],y)
       P=np.zeros_like(mu);P[:,mod.classes_]=mod.predict_proba(F)
      else:P=mu
      push(policy,P)
   out.update({s:[(1.,np.stack(z))] for s,z in Zs.items()})
 return info,out
if __name__=='__main__':
 i,n=map(int,sys.argv[1:]);rows=[];scores=[]
 for j in range(i,10,n):
  k=j%5;fam=['trees','krr'][j//5];D=Path('private/ic');d=np.load(D/f'{fam}{k}.npz')
  X=d['oof'].argmax(2);V=d['test'].argmax(2);y=np.load(D/f'train{k}.npy').astype(int);preds=[]
  for a,b in blocks(range(6)):
   desc=dict(data=fam,key=str(d['names'][a])+'-'+str(d['names'][b]),fold=k,budget=1600)
   info,p=common(desc,X,y,V,10,10,[(a,b)])
   rows.append(info);preds.append((desc,p))
  t=np.load(D/f'test{k}.npy').astype(int)
  for desc,p in preds:scores+=evaluate(desc,p,t)
 D=Path('private/jq')
 for j,folder in enumerate(sorted((D/'input').glob('*'))):
  if j%n!=i:continue
  for s in range(20):
   d=np.load(folder/f'{s}.npz');K=int(d['K']);V=d['E'].astype(int)+1;preds=[]
   for b in [25,100]:
    if len(d['G'])<b:continue
    X=d['A'][:b].astype(int)+1;y=d['G'][:b].astype(int)
    top=np.argsort(-np.mean((X-1)==y[:,None],0),kind='stable')[:2]
    desc=dict(data='judge',key=folder.name,fold=s,budget=b)
    info,p=common(desc,X,y,V,K+1,K,[tuple(top)])
    rows.append(info);preds.append((desc,p))
   t=np.load(D/'truth'/folder.name/f'{s}.npz')['G'].astype(int)
   for desc,p in preds:scores+=evaluate(desc,p,t)
 put('common'+str(i),rows);put('cmp'+str(i),scores)
