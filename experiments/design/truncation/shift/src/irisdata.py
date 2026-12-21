from lyreoutside import *
from lyreheads import calibration
def puti(name,a):
 with open('results/shift/iris-'+name+'.csv','x')as f:
  z=csv.DictWriter(f,fieldnames=list(a[0]));z.writeheader();z.writerows(a)
def panel(d):
 r=list(csv.DictReader(open('results/shift/lyre-new0.csv')))[d]
 b=Path('private/lyre/outside%d.zip'%d).read_bytes()
 assert hashlib.sha256(b).hexdigest()==r['digest']
 raw=zipfile.ZipFile(io.BytesIO(b)).read(r['file'])
 assert hashlib.sha256(raw).hexdigest()==r['raw']
 rows=raw.decode('latin-1').splitlines()[1:]
 if d==0:rows=rows[5::6]
 cols=[[1,2,4,5,11,12],[3,6,8,10,11,12],[2,3,5,6,7,8]][d]
 def get(row):
  parts=row.split([',',';',None][d])
  try:return [float(parts[i].replace(',','.'))for i in cols]
  except (IndexError,ValueError):return [np.nan]*6
 X=np.array([get(row)for row in rows])
 while not np.isfinite(X[-1]).any():X=X[:-1]
 if d==0:X[X==-9999]=np.nan
 if d==1:X[X==-200]=np.nan
 def pairs(a):
  ok=np.isfinite(a).all(1);keep=ok[:-3]&ok[3:]
  return a[:-3][keep],a[3:][keep]
 x,y=pairs(X[:int(.7*len(X))]);w,v=pairs(X[int(.8*len(X)):]);c,z=pairs(X[int(.7*len(X)):int(.8*len(X))])
 mx,sd=y.mean(0),y.std(0);assert sd.min()>0 and min(len(x),len(w))>100
 y=(y-mx)/sd;v=(v-mx)/sd
 scale=y.sum(1).std()
 z=(z-mx)/sd
 return c,np.column_stack([z/np.sqrt(6),z.sum(1)/scale]),x,np.column_stack([y/np.sqrt(6),y.sum(1)/scale]),w,np.column_stack([v/np.sqrt(6),v.sum(1)/scale])

def reorder(s,w,y,v):
 F=np.zeros((8,1+y.shape[1]));np.add.at(F,s,np.column_stack((np.ones(len(y)),y)))
 def cost(src):
  a=F[list(src)].sum(0);return a[1:]@a[1:]/max(1,a[0])
 def split(q):
  best=-1.
  for j in q[1:]:
   a=[q[0],j];b=sorted(set(q)-set(a));val=cost(a)+cost(b)
   if val>best:best=val;order=a+b
  return best+cost(q),order
 best=-1
 for pack in it.combinations(range(1,8),3):
  f=(0,)+pack;g=sorted(set(range(8))-set(f))
  a,u=split(f);b,r=split(g)
  if a+b>best:best=a+b;idx=np.argsort(u+r)
 return idx

def sets(j,n,ext):
 if ext:
  for unit in range(j,30,n):
   d,h,rep=unit//10,(unit//5)%2,unit%5
   c,z,x,y,w,v=panel(d)
   col=slice(0,6)if h==0 else slice(6,7)
   yield str(d),rep,h,927000+100*d+10*h+rep,x,y[:,col],c,z[:,col],w,v[:,col]
 else:
  raw={}
  for pan in [panels(j,n),transfer(j,n)]:
   for desc,_,_,Y,V,x,w in pan:
    check,c,Z=calibration(desc,raw);assert np.array_equal(check,x)
    d=desc['panel'];unit=desc['unit']
    for h,col in enumerate([slice(0,6),slice(6,7)]):
     yield d,unit,h,65400+int(d)*599+unit*2+h,x,Y[:,col],c,Z[:,col],w,V[:,col]
if __name__=='__main__':
 j,n=map(int,sys.argv[1:3]);tag=sys.argv[3];ext=tag=='added';store=Path('private/iris');store.mkdir(parents=True,exist_ok=True)
 res=[]
 tmp=['outside']if ext else ['dev','final']
 old={}
 for prefix in tmp:
  for p in Path('results/shift').glob('lyre-'+prefix+'?.csv'):
   for r in csv.DictReader(p.open()):
    if r['method']=='uniform'and (r.get('stage',r.get('step'))=='native'):
     old[r['panel'],int(r.get('unit',r.get('rep'))),int(r['h'])]=r
 for d,u,h,seed,x,y,c,z,w,v in sets(j,n,ext):
  n0=len(c)
  assert all(np.isfinite(t).all() for t in (x,y,w,v,c,z)) and min(len(x),n0,len(w))>0
  (a,b),s,t,cost=nested(x,y,np.concatenate([c,w]),np.concatenate([z,v]),seed,[1/3]*3)
  t0=t[:n0];t=t[n0:]
  row=old[d,u,h];ls=regress(t[:,0],v,tables(s[:,0],y))
  err=max(abs(ls[i]-float(row['l'+str(i+1)]))for i in range(3))
  order=reorder(s[:,0],t[:,0],y,v)
  path=store/('%s-%s-%s.npz'%(d,u,h))
  with open(path,'xb')as f:np.savez(f,s=s.astype(np.int8),t=t.astype(np.int8),u=t0.astype(np.int8),y=y,v=v,z=z,order=order)
  with path.open('rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
  res.append(dict(panel=d,unit=u,h=h,seed=seed,train=len(y),cal=len(z),test=len(v),err=err,path=path,sha=sha,sec=cost))
  print(d,u,h,err,flush=True)
 puti(tag+str(j),res)
