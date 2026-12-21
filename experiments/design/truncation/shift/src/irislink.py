from iristransfer import *
def one(desc,x,z,y,v):
 def word(q):return q@(1<<np.arange(q.shape[1]-1,-1,-1))
 if x.shape[1]>6:
  p=x.mean(0);h=x.T@(y-y.mean(0))/len(y)
  top=np.argsort(-(h*h).sum(1)/np.maximum(p*(1-p),1e-20),kind='stable')[:6]
  x=x[:,top];z=z[:,top]
 mean=y.mean(0);A=y-mean
 codes=word(x);held=word(z)
 C=np.zeros((64,y.shape[1]));np.add.at(C,codes,A)
 n=np.bincount(codes,minlength=64)
 R=np.zeros_like(C);np.add.at(R,held,v)
 m=np.bincount(held,minlength=64)
 def sq(z):return np.mean((z*z).sum(1))
 all6=sq(v-(R/np.maximum(1,m[:,None]))[held])
 costs={}
 for alpha in [0,5]:
  pred=(C/np.maximum(1,n[:,None]+alpha))[held]+mean
  costs['table'+str(alpha)]=sq(v-pred)
 for alpha in [0,1]:
  U=x-x.mean(0);g=np.linalg.pinv(U.T@U+np.eye(6)*alpha,rcond=1e-10)@(U.T@A)
  costs['affine'+str(alpha)]=sq(v-mean-(z-x.mean(0))@g)
 if desc['tag']=='judge':
  costs['logit']=sq(v-LogisticRegression(C=1.,max_iter=250).fit(x,y[:,0]).predict_proba(z)[:,1:2])if y.std()>0 else sq(v-mean)
 else:costs['logit']=''
 return dict(**desc,all6=all6,unseen=np.mean(n[held]==0),**costs)
if __name__=='__main__':
 j,N=map(int,sys.argv[1:3]);rows=[]
 for desc,s,u,t,y,z,v,order in feed(j,N,['added','road']):
  rows.append(one(dict(tag='sensor',task=desc['panel'],unit=desc['unit'],seed=desc['seed']),s[:,2:],t[:,2:],y,v))
 for tag,task,seed,x,z,y,v,K,a,b in samples(j,N):
  rows.append(one(dict(tag=tag,task=task,unit=seed,seed=seed),x,z,y[:,None],v[:,None]))
 puti('link'+str(j),rows)
