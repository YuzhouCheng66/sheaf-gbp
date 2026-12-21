from loom2validate2 import *
def library(W,l,v,E):
 # minimax relative to each trace's own fully adaptive reward
 A=W/((W@np.diff(np.r_[0,E]))[:,None])
 def utility(z):
  return l*l*z/(v+l*z)
 def fn(z):
  u=z@A;h=energy(l,v,64,u)
  g=A@utility(h)
  return z@g,g
 r=minimize(fn,np.ones(len(A))/len(A),jac=True,method='SLSQP',bounds=[(0,1)]*len(A),constraints=[dict(type='eq',fun=lambda z:z.sum()-1)],options=dict(ftol=1.e-13,maxiter=1000))
 pi=np.maximum(0.,r.x);pi/=pi.sum()
 z=energy(l,v,64,pi@A);gain=A@utility(z);gap=pi@gain-min(gain)
 assert gap<2.e-6,gap
 return z,dict(dual=gap,retention=min(gain),active=int((pi>1.e-7).sum()))
def compare(tag):
 te,mu,l,U=data(tag);D=len(l);v=l[0];l=l[:64]
 X=te-mu;Y=np.mean((X@U[:,:64])**2,axis=0)
 base=np.mean(X**2)
 def per(h):
  a=v/(v+l*h)
  return (Y*(1-a*a)-v*h*(l/(v+l*h))**2)/D
 def make(w):return energy(l,v,64,w)
 perfect=np.array([per(make((np.arange(64)<k).astype(float)))[:k].sum()for k in range(1,65)])
 x,w,E,cert=minimax(l,v,64)
 L=[(name,survival(a.sum(0)),survival(b.sum(0)),b.sum(0)[1:])for name,ms,a,b in transitions() if ms==20]
 W=np.stack([z[1]for z in L]);rows=[]
 h,info=library(W,l,v,E)
 for i,(test,train,q,u)in enumerate(L):
  p=u@perfect;sub=np.delete(W,i,0);unseen,check=library(sub,l,v,E)
  def add(label,source,z,meta):
   g=q@per(z);rows.append(dict(kind=tag,target=test,source=source,method=label,base=base,preview=base-p,mse=base-g,retained=g/p,regret=p-g,**meta))
  for name,t,_,_ in L:add('matched' if name==test else 'other',name,make(t),{})
  add('uniform','all-width',make(np.arange(64,0,-1)),{})
  add('robust','all-width',x,{})
  add('library','8',h,info)
  add('leaveout','7',unseen,check)
  add('pooled','8',make(W.mean(0)),{})
  add('pooled7','7',make(sub.mean(0)),{})
 return rows
if __name__=='__main__':
 ix=int(sys.argv[1]);save('mix'+str(ix),compare(['mnist','fashion','kmnist','cifar'][ix]))
