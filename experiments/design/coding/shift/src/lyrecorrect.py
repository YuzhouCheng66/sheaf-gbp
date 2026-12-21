from lyreexact import *
import io,zipfile
def extra(j,n,mode):
 for d in csv.DictReader(open('results/shift/lyre-source0.csv')):
  panel=d['district']
  path=Path('private/lyre')/(panel+'.zip')
  with path.open('rb')as f:assert hashlib.file_digest(f,'sha256').hexdigest()==d['zip_hash']
  raw=zipfile.ZipFile(path).read(d['file']);assert hashlib.sha256(raw).hexdigest()==d['digest']
  X=np.load(io.BytesIO(raw),allow_pickle=False)[:,:,0].astype(float)
  assert X.shape[1]=={'11':207,'12':325}[panel],X.shape
  groups=np.random.default_rng(98600+int(panel)+100*(mode%3)).permutation(X.shape[1])[:X.shape[1]//6*6].reshape(-1,6)
  for g in range(j,len(groups),n):
   ids=groups[g];a=X[:int(.7*len(X)),ids];b=X[int(.8*len(X)):,ids]
   def subset(a):
    good=np.all(np.isfinite(a)&(a!=0),axis=1);z=good[:-3]&good[3:]
    return a[:-3][z],a[3:][z],np.nonzero(z)[0]
   x,y,ii=subset(a);w,v,jj=subset(b)
   q=np.quantile(x,[1/3,2/3],axis=0)
   def code(z):return (z>=q[0]).astype(int)+(z>=q[1])
   def vals(z):return np.column_stack([z,z.sum(1)])
   ma=vals(y);mb=vals(v)
   if mode==0:
    prof=np.stack([ma[ii%288==u].mean(0)for u in range(288)])
    assert np.isfinite(prof).all()
    ma-=prof[ii%288];mb-=prof[(int(.8*len(X))+jj)%288]
   if mode==3:
    desc=dict(panel=panel,unit=g);yield desc,code(x),code(w),ma,mb,jj*10//(len(b)-3);continue
   mu=ma.mean(0);sd=ma.std(0)
   assert min(len(x),len(w))>100 and min(sd)>0
   scale=np.sqrt([1/6]*6+[1])/sd
   yield dict(mode=mode,panel=panel,unit=g,fit=len(x),test=len(w)),code(x),code(w),(ma-mu)*scale,(mb-mu)*scale,x,w
def blocks(j,n):
 src=list(csv.DictReader(open('results/shift/lyre-speed'+str(j)+'.csv')))
 out=[]
 for desc,x,w,ma,mb,b in extra(j,n,3):
  sd=ma.std(0);mu=ma.mean(0);scale=np.sqrt([1/6]*6+[1])/sd
  a=(ma-mu)*scale;v=(mb-mu)*scale
  for r in src:
   if not(r['kind']=='all'and r['panel']==desc['panel']and int(r['unit'])==desc['unit']):continue
   col=slice(0,6) if r['h']=='0'else slice(6,7)
   l,L=lookup(int(r['branch']),r['word'],'all')
   T=tables(send(x,l,L),a[:,col]);z=send(w,l,L);y=v[:,col];p=np.array([float(r['p'+i])for i in '123'])
   for drop in range(-1,10):
    mask=b!=drop
    loss=regress(z[mask],y[mask],T)
    val=min((np.mean((y[mask]**2).sum(1))-loss)/p)
    if drop<0:assert abs(val-float(r['audit']))<1e-8
    out.append(dict(**desc,h=r['h'],method=r['method'],drop=drop,audit=val,kept=mask.sum()))
 put('block'+str(j),out)
if __name__=='__main__':
 j,n=map(int,sys.argv[1:3]);mode=int(sys.argv[4])
 if mode==0:blocks(j,n)
 solve(bind(sys.argv[3]),extra(j,n,mode),['adjust','perm','other'][mode]+str(j))
