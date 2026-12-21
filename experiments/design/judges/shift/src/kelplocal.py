from kelpnew import newdata,bundle
from kelpstrict import jobs,pairdata,prism,verify,put,R,Design
from kelpreward import reward,splitrb
from itertools import combinations
from time import perf_counter
import numpy as np,csv,sys
def local(a,b,data,k):
 (x,_,_,_),(X,_,_,_)=data
 n=x.shape[1]
 I=np.array(list(combinations(range(n),k)));m=len(I)
 raw=Design(x)
 # weights across possible receipts, then group by each shared restriction
 z=np.vstack([x,X]);y=(z>0).astype(float) if k==3 else (z+1)/2
 assert y.min()>=0 and y.max()<=1
 N=len(x);L=len(X)
 F=y[:,I].mean(2);target=y.mean(1)
 U=np.full(m,1./m)
 M=raw.assign(raw.local.sum((1,2))*.25+(raw.m[I].mean(1)-raw.m.mean())**2) if k==2 else U
 groups={}
 for h,e in enumerate(I):
  for i in e:
   R0=tuple(j for j in e if j!=i)
   groups.setdefault(R0,[]).append((h,i))
 def losses(p,f):
  assert abs(f@p-target).max()<1e-8 and f.min()>=-1.e-10 and f.max()<=1.+1e-10
  sq=((f-target[:,None])**2)@p
  return sq[:N].mean(),sq[N:].mean()
 rows=[]
 def metric(p):
  adj=np.zeros_like(F);stat=np.zeros(len(y));grad=np.zeros(len(y));D=np.zeros(len(y))
  fit=0.;tables=0
  for G,pairs in groups.items():
   h,i=np.array(pairs).T;pi=p[h].sum();w=p[h]/pi
   dep=y[:,G];s=dep.sum(1)
   margin=np.minimum(s,k-1-s)/(k-1)
   t=perf_counter()
   def codes(dep):
    return np.minimum((dep*4).astype(int),3)@(4**np.arange(k-1))
   c=codes(dep[:N]);H=4**(k-1)
   count=np.bincount(c,minlength=H)
   nums=np.zeros((H,len(i)))
   np.add.at(nums,c,y[:N,i])
   estimate=nums/(count[:,None]+16.)
   estimate-= (estimate@w)[:,None]
   fit+=perf_counter()-t;tables+=estimate.size
   change=estimate[codes(dep)]
   adj[:,h]+=margin[:,None]*change
   # exact pointwise first and quadratic terms for fitted rule
   grad+=margin*((change*y[:,i])@p[h]);D+=margin*((change*change)@p[h])
  f=F-2*adj/k**2
  tr,te=losses(p,f);sr,se=losses(p,F)
  floor=(4*grad-2*D)/k**3
  gap=((F-target[:,None])**2-(f-target[:,None])**2)@p
  assert min(gap-floor)>-1e-8
  return tr,te,sr,se,floor[:N].mean(),floor[N:].mean(),fit*1000,tables
 scale=1 if k==3 else 4
 for mode,p in [('uniform',U)]+([('blend',.9*M+.1*U)]if k==2 else []):
  tr,te,sr,se,ft,fe,ms,tables=metric(p)
  rows.append(dict(a=a,b=b,k=k,n=n,fit=N,N=L,mode=mode,raw=scale*losses(M,F)[1],train=scale*tr,test=scale*te,initial=scale*se,gain=scale*(se-te),traingain=scale*(sr-tr),certificate=scale*fe,fitcert=scale*ft,tablems=ms,size=tables))
 return rows
if __name__=='__main__':
 i,N=map(int,sys.argv[1:3]);verify();out=[]
 def add(a,b,data,binary=False):
  out.extend(local(a,b,data,2))
  if binary:out.extend(local(a,b,data,3))
 if i<4:
  data,_=newdata(i);add('new',str(i),bundle(data,'unused'),True)
  dat=reward();b=sorted(set(dat[-2]))[i];add('rb',b,splitrb(dat,b))
 if i<7:
  data,_=newdata(0);b=sorted(set(data)-{'unused'})[i]
  add('nv',b,bundle(data,b))
 for j,(a,b)in enumerate(jobs()):
  if j%N==i:add(a,b,pairdata(a,b),True)
 for j,z in enumerate(csv.DictReader(open(R/'prism-panel.csv'))):
  if j%N==i:add(z['tag'],z['name'],prism(z),z['tag']=='tau')
 put('local'+str(i),out)
