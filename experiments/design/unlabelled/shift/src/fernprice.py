from fernsweep import *
def price(j):
 name,x,source=file(j);out=[];order=np.random.default_rng(830121+j).permutation(4)
 a=np.arange(12).reshape(4,3) if name['law']=='views'else np.arange(12).reshape(3,4).T
 for k in [2,3,4]:
  n=k*3;cols=a[order[:k]].ravel() if k<4 else a.ravel()
  z=x[:,cols];I=sets(n);p=meta(n,2,'views')
  R=((z[:,I].mean(2)-z.mean(1)[:,None])**2).reshape(72,128,-1).mean(1)
  for quality in [0,.5,1]:
   prior=quality*p+(1-quality)/len(I);p0=.7*prior+.3/len(I)
   weights=[]
   for i in range(0,len(x),128):
    if i==0:f=1.
    if i in (512,1024,2048,4096,8192):f=max(.1,512/(i+512))
    weights.append(f)
    if i+128 in [1024,4096,9216]:
     h=i+128;m=R[:h//128];W=np.asarray(weights)
     static=m@prior;delta=m@(p0-prior)
     out.append(dict(**name,source=source,n=n,T=h,quality=quality,prior=static.mean(),uniform=m.mean(),matched=(static+W*delta).mean(),price=W@delta/len(W),share=W.mean()))
 print(j,'OK',flush=True)
 return out
if __name__=='__main__':
 i,n=map(int,sys.argv[1:])
 put('price'+str(i),[r for j in range(i,72,n)for r in price(j)])
