from whisperwearbase import *
import whisperwearbase as wb
from whisperpop import serial
wb.serial=serial
j,n=map(int,sys.argv[1:]);rows=[]
x,y,sets,people=load(j);b=sets=='tr';X=x.reshape(len(x),-1)
t0=time.perf_counter()
M=linear(X[b],y[b]);central=X@M;C=basis(central[b]);P=basis(y[b]);ct=time.perf_counter()-t0
def dump(name,z,seed,sec,fn,bits):
 us=micro(fn)
 for k in range(1,5):log(rows,j,seed,name,k,z[k-1],y,sets,people,sec,us,bits(k))
dump('central',np.tile(central[None],(4,1,1)),0,ct,lambda:X[0]@M,lambda k:2*480*32)
t0=time.perf_counter();W,H=leaf_fit(x,y,sets,people);ft=time.perf_counter()-t0
for seed in range(3):
 tick=time.perf_counter()
 rng=np.random.default_rng(337+seed)
 ix=fastkm(central[b],rng);z=ix[nearest(central,ix)]
 for k in range(1,5):
  if k>1:
   tmp=fastkm(central[b]-z[b],rng);z+=tmp[nearest(central-z,tmp)]
  log(rows,j,seed,'central-vq',k,z,y,sets,people,ct+time.perf_counter()-tick,np.nan,2*480*32+2*k)
 for method in ['raw','one','two','three','full','pred3','mean3','mean15']:
  t0=time.perf_counter()
  if method=='raw':
   a=x;L=np.tile(np.eye(60)[None],(8,1,1))
  else:
   A={'one':P[:,:1],'two':P[:,:2],'three':P[:,:3],'pred3':C[:,:3],'mean3':P[:,:3]}.get(method,np.eye(15))
   L=W@A;a=H@A
  z,call=codebook(x,y,sets,L,a,np.random.default_rng(597+seed),'raw'if method=='raw'else 'mean'if method.startswith('mean')else 'post')
  sec=time.perf_counter()-t0+(0 if method=='raw'else ft)+(ct if method=='pred3'else 0)
  dump(method,z,seed,sec,call,lambda k:24+2*k)
put('wear'+str(j),rows)
