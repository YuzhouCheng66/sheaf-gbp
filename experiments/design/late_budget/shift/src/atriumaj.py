from atriumaff import *
from sklearn.linear_model import LogisticRegression
i,n=map(int,sys.argv[1:])
D=Path('private/jq');rows=[];trace=[];train=[]
for j,folder in enumerate(sorted((D/'input').glob('*'))):
 if j%n!=i:continue
 for s in range(20):
  f=folder/f'{s}.npz';r=D/'truth'/folder.name/f'{s}.npz'
  inp=np.load(f);K=int(inp['K']);V=inp['E'].astype(int)+1
  preds=[]
  for b in [25,100]:
   if len(inp['G'])<b:continue
   X=inp['A'][:b].astype(int)+1;y=inp['G'][:b].astype(int)
   top=np.argsort(-np.mean((X-1)==y[:,None],0),kind='stable')[:2]
   for policy in ['top','joint']:
    pairs=blocks(range(30))if policy=='joint'else [tuple(top)]
    desc=dict(task=folder.name,split=s,budget=b,policy=policy)
    info,P=run(desc,X,y,V,K+1,K,pairs)
    if policy=='top':
     def encode(x):return np.eye(K+1)[x[:,top]].reshape(len(x),-1)
     if len(np.unique(y))>1:
      clf=LogisticRegression(C=1.,max_iter=200).fit(encode(X),y)
      p=np.zeros((len(V),K));p[:,clf.classes_]=clf.predict_proba(encode(V))
      P['logistic']=[(1.,np.stack([p,p]))]
     else:P['logistic']=P['prior']
    train.append(info);preds.append((desc,P))
  target=np.load(r)['G'].astype(int)
  for desc,P in preds:rows.extend(evaluate(desc,P,target))
  trace.append(dict(task=folder.name,split=s,input=sha(f),target=sha(r)))
 print(folder.name,flush=True)
put('ajtest'+str(i),rows);put('ajfit'+str(i),train);put('ajinput'+str(i),trace)
