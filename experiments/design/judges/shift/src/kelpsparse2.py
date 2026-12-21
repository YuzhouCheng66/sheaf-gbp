from kelpnew import newdata,bundle
from kelpstrict import jobs,pairdata,prism,verify,put,R
from kelpgauss2 import bp
from itertools import combinations,product
from time import perf_counter
import numpy as np,csv,sys
def sparse(a,b,data):
 (x,_,_,_),(X,_,_,_)=data
 x=(x>0).astype(float);X=(X>0).astype(float);n=x.shape[1]
 if n==6:
  E=list(combinations(range(4),2));I=np.array([[j for j,e in enumerate(E)if i in e]for i in range(4)])
 else:
  assert n>=7
  I=(np.arange(n)[:,None]+np.array([0,1,3]))%n
 m=len(I);assert len(set(np.bincount(I.ravel())))==1
 assert all(len(set(e)&set(f))<=1 for e,f in combinations(I,2))
 D=np.vstack([np.repeat(np.eye(m),3,axis=1),-np.eye(n)[I.ravel()].T])
 G=D[:-1];M=G@G.T
 u=x[:,I]
 g=np.mean(u*u.mean(2)[:,:,None],axis=0).ravel()
 rhs=G@g
 start=perf_counter();sol=np.linalg.solve(M,rhs);direct=(perf_counter()-start)*1e6
 start=perf_counter();t,steps,bd,rho,traffic,_,_=bp(M,rhs);bpt=(perf_counter()-start)*1e6
 err=max(abs(G.T@(t-sol)))
 assert err<1.e-8
 q=g-G.T@sol
 assert max(abs(D@q))<1.e-10
 d=q.reshape(m,3)
 upper=(q@q)/m
 def cov(z):
  delta=(z[:,I]*d).sum(2)
  init=z[:,I].mean(2)-z.mean(1)[:,None]
  return np.mean(init**2),np.mean(init*delta),np.mean(delta**2)
 tr,linear,quad=cov(x);te,c,h=cov(X)
 assert abs(upper-linear)<1.e-10
 alpha=0. if upper<1.e-18 else min(1/(3*q.max()),linear/(quad+.02*upper))
 w=1/3-alpha*d
 assert w.min()>-1.e-10 and abs(w.sum(1)-1).max()<1.e-10
 loss=lambda z:np.mean(((z[:,I]*w).sum(2)-z.mean(1)[:,None])**2)
 train=loss(x);test=loss(X)
 assert abs(te-test-2*alpha*c+alpha**2*h)<1.e-10 and train<=tr+1.e-10
 return dict(a=a,b=b,n=n,m=m,N=len(X),energy=upper,rate=alpha,initial=te,test=test,gain=te-test,train=tr,traingain=tr-train,minweight=w.min(),err=err,rho=rho,steps=steps,traffic=traffic,direct_us=direct,bp_us=bpt,heldgrad=c,second=h)
if __name__=='__main__':
 i,N=map(int,sys.argv[1:3]);verify();out=[]
 if i<4:
  data,_=newdata(i);out.append(sparse('new',i,bundle(data,'unused')))
 if i==0:
  y=np.array(list(product([0,1],repeat=5)))[:,[0,0,1,2,3,4]]
  out.append(sparse('synthetic',0,[(y,None,None,None)]*2));assert out[-1]['gain']>1e-6
 for j,(a,b)in enumerate(jobs()):
  if j%6+4==i:out.append(sparse(a,b,pairdata(a,b)))
 for j,z in enumerate(z for z in csv.DictReader(open(R/'prism-panel.csv'))if z['tag']=='tau'):
  if j+4==i:out.append(sparse('tau',z['name'],prism(z)))
 put('cycles'+str(i),out)
