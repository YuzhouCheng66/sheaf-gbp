from lyreexact import *
import io,zipfile
def transfer(j,n):
 for d in csv.DictReader(open('results/shift/lyre-source0.csv')):
  panel=d['district']
  path=Path('private/lyre')/(panel+'.zip')
  with path.open('rb')as f:assert hashlib.file_digest(f,'sha256').hexdigest()==d['zip_hash']
  raw=zipfile.ZipFile(path).read(d['file']);assert hashlib.sha256(raw).hexdigest()==d['digest']
  X=np.load(io.BytesIO(raw),allow_pickle=False)[:,:,0].astype(float)
  assert X.shape[1]=={'11':207,'12':325}[panel],X.shape
  groups=np.random.default_rng(98600+int(panel)).permutation(X.shape[1])[:X.shape[1]//6*6].reshape(-1,6)
  for g in range(j,len(groups),n):
   ids=groups[g];a=X[:int(.7*len(X)),ids];b=X[int(.8*len(X)):,ids]
   def subset(a):
    good=np.all(np.isfinite(a)&(a!=0),axis=1);z=good[:-3]&good[3:]
    return a[:-3][z],a[3:][z]
   x,y=subset(a);w,v=subset(b)
   q=np.quantile(x,[1/3,2/3],axis=0)
   def code(z):return (z>=q[0]).astype(int)+(z>=q[1])
   def vals(z):return np.column_stack([z,z.sum(1)])
   ma=vals(y);mb=vals(v);mu=ma.mean(0);sd=ma.std(0)
   assert min(len(x),len(w))>100 and min(sd)>0
   scale=np.sqrt([1/6]*6+[1])/sd
   yield dict(panel=panel,unit=g,fit=len(x),test=len(w)),code(x),code(w),(ma-mu)*scale,(mb-mu)*scale,x,w
if __name__=='__main__':
 j,n=map(int,sys.argv[1:3]);solve(bind(sys.argv[3]),transfer(j,n),'speed'+str(j))
