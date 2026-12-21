from kelpdesign import *
import sys
def test_graph(a,b,data,name='mean',w=None,detail=False):
 (x,y,g,_),(X,Y,G,bill)=data;n,t=x.shape;N=len(X)
 d=Design(x,w=w)
 teacher=x@d.w;target=X@d.w;human=Y is not None
 F=np.mean((target-Y)**2) if human else -1.
 desc=dict(src=a,dst=b,config=name,n=n,eval=N,groups=len(set(G)),judges=t,full=F)
 tab=[];scores={};directions=[]
 vals=X[:,d.ij]
 def measure(label,p,B,unbiased):
  bias=B-target[:,None];shift=bias@p
  individual=(bias**2)@p
  mse=individual.mean()
  var=max(0.,mse-np.mean(shift**2))
  agg=var/N+shift.mean()**2
  tg=np.mean((B-Y[:,None])**2@p)if human else -1.
  if unbiased:
   assert abs(shift).max()<2.e-8
   if human:assert abs(tg-F-mse)<1.e-8
  row=dict(**desc,method=label,loss=mse,human=tg,agg=agg,meanbias=shift.mean(),bias2=np.mean(shift**2),worst=abs(shift).max(),outside=np.mean((abs(B)>1+1e-8)@p),probmax=p.max())
  for j,col in enumerate(['seconds','tokens']):
   if bill is not None and bill.size and j<bill.shape[-1]:
    z=bill[:,:,j];sel=np.isfinite(z).all(1)
    row[col]=(z[sel]@(d.inc.T@p)).mean() if np.any(sel)else -1.
    row[col+'full']=z[sel].sum(1).mean() if np.any(sel)else -1.
    row[col+'N']=sum(sel)
   else:row[col]=row[col+'full']=-1.;row[col+'N']=0
  tab.append(row);scores[label]=individual
 schemas=list(d.make())
 for method,p,beta,off,info in schemas:
  B=np.einsum('nei,ei->ne',vals,beta)+off
  measure(method,p,B,True);tab[-1].update(info)
  if method=='joint':
   if detail:
    for edge,q,k,c in zip(d.ij,p,beta,off):
     directions.append(dict(src=a,dst=b,config=name,i=edge[0],j=edge[1],prob=q,beta_i=k[0],beta_j=k[1],offset=c))
   measure('clip',p,np.clip(B,-1,1),False)
 # Compare conditional affine transfer and deterministic predictors trained only at source.
 base=x[:,d.ij];mu=base.mean(0);A=base-mu
 D=np.einsum('nei,nej->eij',A,A)+np.eye(2)
 controls=[('proxy',teacher)]
 if y is not None and human:controls.append(('supervised',y))
 for lab,o in controls:
  beta=np.linalg.solve(D,np.einsum('nei,n->ei',A,o-o.mean()))
  O=o.mean()+np.einsum('nei,ei->ne',vals-mu,beta)
  val=o.mean()+np.einsum('nei,ei->ne',A,beta)
  loss=np.mean((val-o[:,None])**2,axis=0)
  best=loss.argmin()
  for tag,p in [('uniform',d.u),('joint',schemas[5][1]),('best',np.eye(len(loss))[best])]:
   measure(lab+tag,p,O,False)
 R0=base.mean(-1)
 best=np.mean((R0-teacher[:,None])**2,axis=0).argmin()
 measure('bestpair',np.eye(len(d.u))[best],vals.mean(-1),False)
 for row in tab:
  for k in info:row.setdefault(k,-1)
  for k in ['uniform','match','matchFit','joint']:
   paired=scores[row['method']]-scores[k]
   row['vs'+k]=(paired< -1.e-10).sum()
   if N>1:
    gm=np.unique(G,return_inverse=True)[1]
    row['se'+k]=np.linalg.norm(np.bincount(gm,weights=paired-paired.mean()))/N
   else:row['se'+k]=0.
 return tab,directions
def prism(z):
 data=[]
 for flag in ['fit','eval']:
  p=Path('private/prism')/(z['tag']+z['rep']+'-'+flag+'.npz')
  assert digest(p)==z[flag]
  u=np.load(p);x=u['X'].mean(2)*2-1
  data.append((x,None,np.arange(len(x)),u['cost'].sum(2)[:,:,None] if z['tag']=='tau'else None))
 return data
def run(j,N):
 verify();out=[];model=[]
 for h,(a,b)in enumerate(jobs()):
  if h%N!=j:continue
  dat=pairdata(a,b)
  r,l=test_graph(a,b,dat,detail=True);out.extend(r);model.extend(l)
 for h,z in enumerate(csv.DictReader(open(R/'prism-panel.csv'))):
  if h%N!=j:continue
  r,l=test_graph(z['tag'],z['name'],prism(z));out.extend(r)
 put('pair'+str(j),out);put('model'+str(j),model)
if __name__=='__main__':run(*map(int,sys.argv[1:3]))
