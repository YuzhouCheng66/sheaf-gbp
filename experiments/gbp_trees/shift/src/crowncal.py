"""Secondary ECE for SST. The archived 'cal' field of crown-sst.csv is MAE."""
from crownfit import *
from collections import defaultdict
h=defaultdict(list);X=np.load(P/'sst-test.npy');Z0=X[X[:,1]==1,3:]
for z in tab('predict'):
 X=transform(Z0,z['side']);k=code(X[:,3:])
 y=X[:,:3];a=np.fromstring(z['table'],sep=' ').reshape(16,3)[k]
 v=np.minimum((a*10).astype(int),9)
 ece=sum(abs(np.where(v==j,a-y,0.).sum()) for j in range(10))/a.size
 h[z['side'],z['n'],z['method']].append([abs((a-y).mean()),abs(a-y).mean(),ece])
out=[]
for z in tab('sst'):
 m,b,e=np.mean(h[z['side'],z['n'],z['method']],axis=0);assert abs(float(z['cal'])-b)<1.e-10
 out.append(dict(side=z['side'],n=z['n'],method=z['method'],mae=b,absbias=m,ece10=e))
save('calibration',out)
