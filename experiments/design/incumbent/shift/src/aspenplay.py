from larchcap import *
from larchsafe import tests
import hashlib
def putrows(tag,rows):
 with (O/('aspen-'+tag+'.csv')).open('x')as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
@lru_cache(None)
def lib():
 a=ct.CDLL(os.environ['ASPEN_SO'])
 V=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
 Y=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
 a.play.argtypes=[V,ct.c_int,ct.c_int,Y,ct.c_int,V,ct.c_int,V,Y,ct.c_int,ct.c_int,Y,V]
 a.play.restype=ct.c_double
 a.bell.argtypes=[V,ct.c_int,ct.c_int,Y,ct.c_int,V,V,V,ct.c_double,V,V,ct.c_int]
 a.bell.restype=ct.c_double
 return a
@lru_cache(None)
def schedule(M):
 c=np.zeros(M+1);C=0
 for m in range(2,M+1):
  k=min(2.,2*(m-1)/C) if C else 2.
  c[m]=k;C+=(m-1)*k-C*k*k/4
 return c,C
def capped(mu,d,k):
 ok=d>0;p=d[ok];A=incidence(sets(12)[ok]).T
 z=linprog(-mu[ok],A_eq=A,b_eq=np.full(12,1/6),bounds=np.c_[np.zeros(len(p)),k*p],method='highs-ds',options={'threads':1})
 assert z.success
 q=d.copy();q[ok]=np.maximum(z.x,0)
 assert np.max(q-k*d)<1.e-8
 return q
def layers(mu,d):
 I=sets(12);i,j=I.T;T=np.full((12,12),np.inf)
 T[i,j]=T[j,i]=np.where(d>0,-mu,np.inf)
 Q=[]
 for _ in range(round((d>0).sum()/6)):
  x,y=linear_sum_assignment(T);C=np.zeros_like(T);C[x,y]=1/12;T[x,y]=np.inf
  Q.append(C[i,j]+C[j,i])
 return np.array(Q)
def twins(q,d,K):
 return np.vstack([q]+[np.maximum(0,(K*d-q)/(K-1))]*(K-1))
def scores2(X,d,H,U):
 I=sets(12);j,r,y=draw2(d,U[:H,0],X[:H],I)
 ct0=np.bincount(j,minlength=len(d));s=np.bincount(j,weights=r,minlength=len(d))
 return (s+8*r.mean())/(ct0+8)
def make(mu,d,name):
 if name=='peel':return layers(mu,d)
 if name=='raw':
  q=assign(np.where(d>0,-mu,np.inf));k=int(np.ceil(max(q[d>0]/d[d>0])-1e-9))
 else:
  k=int(name[3:]);q=capped(mu,d,k)
 return twins(q,d,k)
def setupdata(j):
 a,X,d=extra(j);P=Path('private/aspen')
 P.mkdir(parents=True,exist_ok=True)
 out=P/('w%d.npy'%j)
 if out.exists():assert np.array_equal(np.load(out),X)
 else:
  with out.open('xb')as f:np.save(f,X)
 return dict(j=j,task=a['task'],N=len(X),sha=hashlib.sha256(out.read_bytes()).hexdigest())
def restorew(j):
 p=Path('private/aspen')/('w%d.npy'%j)
 with open(O/('aspen-wcache%d.csv'%(j%10)))as f:r=next(z for z in csv.DictReader(f)if int(z['j'])==j)
 assert hashlib.sha256(p.read_bytes()).hexdigest()==r['sha']
 I=sets(12)//4;d=(I[:,0]!=I[:,1]).astype(float)
 return r['task'],np.load(p),d/d.sum()
if __name__=='__main__':
 i,n=map(int,sys.argv[1:]);putrows('wcache'+str(i),[setupdata(j)for j in range(i,27,n)])
