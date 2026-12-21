"""SST held-out risk, conditional independence and compiled prediction cost."""
from crownfit import *
from scipy.special import xlogy
from collections import defaultdict
ntr=int(tab("intake")[0]['eligible'])
def calibration(a,y):
 v=np.minimum((a*10).astype(int),9);return sum(abs(np.where(v==j,a-y,0.)).sum()for j in range(10))/a.size
def cond(x,y,z):
 B=2*y+4*z
 def g(a):
  t=np.bincount(a+B,minlength=8).reshape(2,2,2)
  den=t.sum(1)[:,None,:]*t.sum(2)[:,:,None]
  return xlogy(t,t*t.sum((1,2))[:,None,None]/den.clip(1)).sum()/len(x)
 return g(x),g
def diagnose(A,s):
 rng=np.random.default_rng(534270);records=[]
 for i,j,l in [(1,2,0),(3,4,1),(5,6,2),(0,3,1),(0,4,1),(0,5,2),(0,6,2)]:
  x,y,z=A[:,[i,j,l]].T;obs,g=cond(x,y,z)
  N=1999;b=0;L=[np.flatnonzero(z==k)for k in [0,1]]
  v=x.copy()
  for t in range(N):
   for a in L:v[a]=rng.permutation(x[a])
   b+=int(g(v)>=obs-1.e-14)
  c=np.corrcoef([x,y,z]);gap=c[0,1]-c[1,2]*c[0,2]
  records.append(dict(side=s,i=i,j=j,given=l,n=len(x),info=obs,gap=gap,pval=(b+1)/(N+1),adjust=min(1.,7*(b+1)/(N+1))))
 return records
def main():
 stats=[];decomp=[];diagn=[];risk=[]
 source=np.load(P/'sst-test.npy');keep=source[:,1]==1
 records=tab('predict')
 for side in ['pos','neg']:
  Y=transform(source[:,3:],side);A=Y[keep];idx=code(Y[:,3:]);y=Y[:,:3]
  diagn.extend(diagnose(A,side))
  d=defaultdict(list)
  for row in records:
   if row['side']==side:d[int(row['n']),row['method']].append(row)
  for (n,k),L in d.items():
   assert len(L)==(1 if n==ntr else 32)
   F=np.array([np.fromstring(z['table'],sep=' ').reshape(16,3)for z in L])
   ix=labels[L[0]['kind']];cells=np.unique(ix,return_index=True)[1]
   if k=='prior':ix=np.zeros_like(ix);cells=cells[:1]
   B=np.ascontiguousarray(F[:,cells])
   assert abs(B[:,ix]-F).max()<1.e-8
   U=ix[idx];M=B[0];clock=time.perf_counter_ns;ts=[]
   for _ in range(31):
    t=clock();a=M[U];ts.append((clock()-t)/len(U))
   hat=F[:,idx];e=np.square(hat-y).mean(0);r=e.mean(1)
   out=dict(side=side,n=n,method=k,units=len(A),loss=r[keep].mean(),all=r.mean(),root=e[keep,0].mean(),parents=e[keep,1:].mean(),cal=np.mean([calibration(v[keep],y[keep])for v in hat]),bits=int(np.ceil(np.log2(len(cells)))),storage=M.nbytes,ns=np.median(ts),fit=np.median([float(z['fit'])for z in L]))
   stats.append(out)
   risk.append(dict(side=side,n=n,method=k,scores=' '.join(map(str,r[keep]))))
   if k=='tree':
    decomp.append(dict(side=side,n=n,**{t:np.mean([float(z[t])for z in L])for t in ['nonlin','count','countlinear']}))
 save('sst',stats);save('cases',risk);save('markov',diagn);save('estimate',decomp)
if __name__=='__main__':main()
