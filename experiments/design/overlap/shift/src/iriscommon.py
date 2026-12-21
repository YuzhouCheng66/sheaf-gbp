from lyrebase import *
def puti(name,a):
 with open('results/shift/iris-'+name+'.csv','x')as f:
  z=csv.DictWriter(f,fieldnames=list(a[0]));z.writeheader();z.writerows(a)
def feed(j,n,tags):
 for tag in tags:
  for r in csv.DictReader(open('results/shift/iris-'+tag+str(j)+'.csv')):
   p=Path(r['path'])
   with p.open('rb')as f:assert hashlib.file_digest(f,'sha256').hexdigest()==r['sha']
   assert float(r['err'])<1.e-7
   with np.load(p)as d:
    desc={k:r[k]for k in ['panel','unit','h','seed']}
    yield desc,*[d[k].astype(int)for k in ['s','u','t']],d['y'],d['z'],d['v'],d['order']
def coder(lib,s,y):
 Y=np.zeros((len(y),7));Y[:,:y.shape[1]]=y;Y[:,6]=y[:,0]
 B,_=relaybook('low')
 D,I,S,_=run(lib,sufficient(1-s,Y),B,[0,1])
 ix=I[0,1];l,L=lookup(ix[0],ix[1:],'low')
 assert (l==0).all()
 return L,D[0],I[0],S[0]
def index(X):return X[:,2:]@(1<<np.arange(5,-1,-1))
def dec(s,y):
 T=tables(s,y);a=np.zeros((16,y.shape[1]));a[2:]=np.vstack(T)
 return a
