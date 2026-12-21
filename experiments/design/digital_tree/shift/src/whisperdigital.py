from whisperpop import *
from scipy.special import ndtri
from scipy.optimize import brentq,linprog
sid,n=map(int,sys.argv[1:])
def phi(p):return np.exp(-ndtri(p)**2/2)/np.sqrt(2*np.pi)
def A(p):return 2*phi(p)**2/(1-p*p)
def F(p):return phi(p)**2/(p*(1-p))
def da(p):return 2*(p/(1-p*p)-ndtri(p)/phi(p))*A(p)
def df(p):return (-2*ndtri(p)/phi(p)+(2*p-1)/p/(1-p))*F(p)
p1=brentq(da,.501,.9);p0=A(p1)/(2*F(.5)-A(p1))
slope=(-df(p0)/F(.5))/(da(p0)/A(p1)-df(p0)/F(.5))
def frontier(M):
 ref=M.max(0);N=M/ref
 i=N.min(1).argmax()
 u,v=M.shape
 lp=linprog(np.r_[np.zeros(u),-1.],A_ub=np.c_[-N.T,np.ones(v)],b_ub=np.zeros(v),A_eq=np.r_[np.ones(u),0.][None,:],b_eq=[1.],bounds=(0,None))
 assert lp.success and -lp.fun>=min(N[i])-1.e-8
 return dict(worst=min(N[i]),mix=-lp.fun,win=i,**{'ref'+str(k+1):x for k,x in enumerate(ref)})
a=[];b=[];c=[]
for idx,t in enumerate([0,.0001,.001,.005,.01,.025,.05,.075,.10,.125,.25,.5,1.,2.,4.,8.]):
 if idx%n!=sid:continue
 # All pairs of marginal probabilities .05,...,.95 and special analytic values.
 # The conditional score for t>0 is E[Y|M]/(t sqrt(2)).
 grid=np.unique(np.r_[np.arange(5,96)/100,p0,p1,1-p0,1-p1])
 if t==0:
  prob=np.stack([grid,1-grid])
  moment=np.stack([-phi(grid),phi(grid)])
  H=np.einsum('ix,jy->ijxy',prob,prob)
  V=(np.einsum('ix,jy->ijxy',prob,moment)+np.einsum('ix,jy->ijxy',moment,prob))/np.sqrt(2)
 else:
  z,w=roots_hermitenorm(301);w/=w.sum()
  P=ndtr(ndtri(grid)[None,:]*np.sqrt(1+t)-z[:,None]*np.sqrt(t))
  X=np.stack([P,1-P])
  H=np.einsum('inx,jny,n->ijxy',X,X,w,optimize=True)
  V=np.einsum('inx,jny,n->ijxy',X,X,w*z/np.sqrt(2*t),optimize=True)
 h=H.reshape(4,-1);v=V.reshape(4,-1)
 top=(v*v/h).sum(0);first=[];second=[]
 # binary partitions, second bit distinguishes up to two subcells per side
 for mask in range(1,8):
  pick=[j for j in range(4)if (mask>>j)&1];other=[j for j in range(4)if j not in pick]
  def cell(k):return v[k].sum(0)**2/h[k].sum(0)
  first.append(cell(pick)+cell(other))
  if len(pick)==2:second.append(top)
  else:
   g=other if len(other)==3 else pick;f=pick if len(pick)==1 else other
   second.append(cell(f)+np.maximum.reduce([cell([i])+cell([j for j in g if j!=i])for i in g]))
 M=np.column_stack([np.ravel(first),np.ravel(second)])
 u=frontier(M);i=np.flatnonzero(grid==p0)[0];q=i*len(grid)+i
 u.update(t=t,p1=p1,p0=p0,A=A(p1),J2=F(.5),rho=F(p0)/F(.5),weight=slope,outside=slope+(1-slope)*(1+F(.25)/F(.5))/2,precommitted=min(M[q]/M.max(0)),first=M[q,0],second=M[q,1],total=len(M))
 assert abs(M[q,1]-top[q])<1e-9 and abs(M[:,1].max()-top.max())<1e-9
 a.append(u)
 scores=[]
 for g,groups in enumerate([[4],[3,1],[2,2],[2,1,1],[1,1,1,1]]):
  for lev in [1.,.6,.75,.9,1.1,1.25,1.4,1.55,1.7]:
   th=lev*np.sqrt(1+t);tab=local(t,th,121)
   _,_,pred=design(t,th,121,tab,groups)
   p,x=laws(t,th,301,tab,groups)
   G=gain(p,x,pred)
   row=dict(t=t,g=g,lev=lev,i=len(scores),**{'v'+str(k+1):v for k,v in enumerate(G)})
   scores.append(G);c.append(row)
 M=np.array(scores)
 info=frontier(M);ref=oracle(t) if t else np.ones(4)*8
 j=(M/ref).min(1).argmax();info.update(t=t,g=info['win']//9,real=j,realratio=min(M[j]/M.max(0)))
 b.append(info)
put('price'+str(sid),a);put('menu'+str(sid),b);put('library'+str(sid),c)
