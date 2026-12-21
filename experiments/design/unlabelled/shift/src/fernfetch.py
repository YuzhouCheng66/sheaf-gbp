from fernbase import *
from kelpcatalog import grab
from sklearn.datasets import load_svmlight_file
import bz2
targets=['connect-4','letter.scale','poker.bz2','shuttle.scale','acoustic.t','mnist.bz2']
def prep(k):
 name=targets[k]
 path=D/('fresh'+str(k));url='https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/multiclass/'+name
 if not path.exists():
  b=grab(url,cap=120000000)
  with path.open('xb')as f:f.write(b)
 A,b=load_svmlight_file(io.BytesIO(bz2.decompress(path.read_bytes())if name.endswith('.bz2')else path.read_bytes()),dtype=np.float32,**({'n_features':784,'zero_based':False}if k==5 else {}))
 x=A.toarray()
 if k==5:x=x.reshape(-1,14,2,14,2).mean((2,4)).reshape(-1,196)
 sel=np.unique(x,axis=0,return_index=True)[1]
 labs=np.unique(b);y=(b<=labs[(len(labs)//2-1)if k in (1,5)else 0]).astype(float)
 assert np.isfinite(x).all() and len(sel)>4096
 return x[sel].astype(float),y[sel],dict(k=k,name=name,url=url,rows=len(x),unique=len(sel),d=x.shape[1],classes=len(labs),sha=digest(path))
if __name__=='__main__':
 i,n=map(int,sys.argv[1:]);rec=prep(i)[2];print(rec,flush=True);put('fetch'+str(i),[rec])
