from fernstream import *
from kelpalign import read,ident
from scipy.special import expit
def cases(k):
 files=info('verdict')[:16]+info('reserve')
 assert len(files)==54
 keys=[ident(r) for r in read(files[0])]
 assert len(keys)==len(set(keys))==2406
 cols=[]
 for f in files[k*12:k*12+12]:
  z={ident(r):r.get('nv_accuracy') for r in read(f)}
  assert set(keys)<=set(z) and len(z)==len(read(f))
  cols.append(np.array([z[l]for l in keys],float))
 x=np.stack(cols,1);good=(x>=0)&(x<=1)
 yield 'full',np.where(good,x,.5)
 u=np.flatnonzero(good.all(1));a=np.unique([' '.join(keys[i][0].lower().split())for i in u],return_index=True)[1]
 yield 'unique',x[u[a]]
def run(k,i):
 res=[]
 for tag,z in cases(k):
  N=len(z);match=evaluate(z,plain(assign(statistics(z)[:,0]))).mean()
  for rep in range(i,i+2):
   g=np.random.default_rng(880441+100*k+rep)
   x=z[g.permutation(N)];u=g.uniform(size=N)
   for mode in ['adaptMean','adapt']:
    y,L,rec=stream(x,'views',u,mode,N=N,track=True)
    b=np.concatenate([draw(x[l:h],plain(p),u[None,l:h])[0]for l,h,p,_ in L])
    w=expit(2*np.r_[0,np.cumsum((b-.5)**2-(y-.5)**2)[:-1]])
    E=[];R=[];Z=[]
    for l,h,p,H in L:
     m=x[l:h].mean(1)[:,None]
     raw=x[l:h,sets(12)].mean(2)-m
     edge=predict(x[l:h],(p,H))-m
     mix=raw+w[l:h,None]*(edge-raw)
     E.extend((edge**2)@p);R.extend((raw**2)@p);Z.extend((mix**2)@p)
    res.append(dict(block=k,condition=tag,N=N,draw=rep,mode=mode,uniform=x.var(1).mean()*5/11,match=match,risk=np.mean(E),raw=np.mean(R),mix=np.mean(Z),last=np.mean(E[-N//4:]),**rec))
  print(k,tag,'OK',flush=True)
 return res
if __name__=='__main__':
 i,n=map(int,sys.argv[1:]);assert n==10
 put('vote'+str(i),[r for k in range(4)for r in run(k,2*i)])
