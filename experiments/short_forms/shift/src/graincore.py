"""Split-specific loaders. No response data accessed on module import."""
from pulsefixed import *
P=Path('private/grain')
def output(label,V):
 with (R/('grain-'+label+'.csv')).open('x')as f:
  w=csv.DictWriter(f,fieldnames=list(V[0]));w.writeheader();w.writerows(V)
 print(label,len(V),flush=True)
def table(label):
 with (R/('grain-'+label+'.csv')).open()as f:return list(csv.DictReader(f))
def collect(label,fn):
 try:
  rows=table('panel')
  V=[x for i,z in enumerate(rows)if i%c.size==c.rank for x in fn(z)]
  H=c.gather(V,root=0)
  if not c.rank:output(label,sorted(sum(H,[]),key=lambda z:(z['tag'],int(z['idx']))))
 except BaseException:traceback.print_exc();c.Abort(1)
def base(z):return {k:z[k]for k in ('tag','idx','mode','rep')}
@lru_cache(None)
def arrays(t,label):
 with np.load(P/f'{t}-{label}.npz')as f:return f['X'].astype(float),f['mask'],f['lens']
def sample(z,label='train'):
 a,m,lens=arrays(z['tag'],label);i=int(z['idx'])
 C,T=np.flatnonzero(m[i]),np.flatnonzero(~m[i])
 assert strq(C)==z['candidates']
 h=dict(C=C,T=T,I=ids(T),key=np.tile(np.repeat([1.,-1.],5),32),dom=np.zeros(32,int),d=10,k=8)
 return a[i],h,lens[i]
