import numpy as np, sys,csv
rows=[]
for seed in range(int(sys.argv[1]),32,int(sys.argv[2])):
 rng=np.random.default_rng(810330+seed)
 x=rng.standard_normal((2,12288,16));y=rng.standard_normal((2,12288,16))*.25
 y[0,:,0]+=2*x[0,:,0];y[1]+=x[1]
 X=x[:,8192:];Y=y[:,8192:]
 Y2=np.mean((Y**2).sum(2),axis=1)
 for n in [0,128,1024,8192]:
  if n:
   H=np.linalg.inv(np.linalg.cholesky(x[:,:n].transpose(0,2,1)@x[:,:n]/n+.001*np.eye(16)))
   D=np.einsum('aij,bjk->abik',H@x[:,:n].transpose(0,2,1),y[:,:n])/n
  else:
   H=np.stack([np.eye(16)]*2);D=np.zeros((2,2,16,16));D[0,0,0,0]=2;D[1,1]=np.eye(16)
  def policy(w):
   score=[];err=[]
   for a in range(2):
    G=sum(w[j]*(D[a,j]@D[a,j].T)for j in range(2))
    val,U=np.linalg.eigh(G);U=U[:,::-1]
    E=H[a].T@U;z=X[a]@E
    d=(np.sqrt(np.mean((x[a,:n]@E)**2,axis=0))if n else np.ones(16))*4/127
    q=np.rint(z/d).clip(-127,127).astype(np.int8)*d
    score.append([val[-1],val.sum()])
    def loss(v,k):
     return sum(w[j]*np.mean(np.sum((v[:,:k]@(U[:,:k].T@D[a,j])-Y[j])**2,1))for j in range(2))
    err.append([[loss(z,k),loss(q,k)] for k in [1,16]])
   return np.array(score),np.array(err)
  prob=np.array([.8,.2])
  f,g=policy([.5,.5]);ww=f.max(0)@prob
  losses=prob@g[f.argmax(0),np.arange(2)]
  for e in [0,.2,.4,.5,.6,.7,.8,1]:
   tg=0;tt=np.zeros(2)
   for b in [0,1]:
    h,u=policy([(.25+e*.25 if j==b else .25-e*.25)for j in [0,1]])
    v=h@prob
    # break analytic ties in favor of the proxy
    a=b if abs(v[0]-v[1])<1e-11 else v.argmax()
    tg+=v[a];tt+=prob@u[a]
   if not n:assert abs(ww-3.2)<1e-9 and abs(tg-2*(1+e))<1e-9
   rows.append(dict(seed=seed,n=n,e=e,fit=(tg-ww)/11,exact=(2*(1+e)-3.2)/11,floatdiff=(losses[0]-tt[0])/11,intdiff=(losses[1]-tt[1])/11,width=losses[1]/11,task=tt[1]/11))
with open('results/shift/field-ramp'+sys.argv[1]+'.csv','x')as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
