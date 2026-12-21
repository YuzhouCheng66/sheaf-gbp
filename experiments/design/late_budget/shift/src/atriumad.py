from atriumaff import *
i,n=map(int,sys.argv[1:])
rows=[];train=[];trace=[];D=Path('private/ic')
for j in range(i,10,n):
 k=j%5;family=['trees','krr'][j//5]
 f=D/f'{family}{k}.npz'
 for p in [f,D/f'train{k}.npy',D/f'test{k}.npy']:trace.append(dict(path=str(p),digest=sha(p)))
 d=np.load(f)
 X=d['oof'].argmax(2);V=d['test'].argmax(2)
 y=np.load(D/f'train{k}.npy').astype(int)
 assert X.shape==(1600,6)and V.shape==(400,6)
 preds=[]
 for u,v in blocks(range(6)):
  desc=dict(family=family,fold=k,pair=str(d['names'][u])+'-'+str(d['names'][v]))
  info,P=run(desc,X,y,V,10,10,[(u,v)])
  train.append(info);preds.append((desc,P))
 target=np.load(D/f'test{k}.npy').astype(int)
 for desc,P in preds:rows.extend(evaluate(desc,P,target))
put('adtest'+str(i),rows);put('adfit'+str(i),train);put('adinput'+str(i),trace)

if i==0:check()
