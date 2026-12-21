from kelpcatalog import *
import numpy as np,io,bz2
from sklearn.datasets import load_svmlight_file
targets=['binary/a9a','binary/ijcnn1.bz2','binary/covtype.libsvm.binary.bz2','binary/skin_nonskin','binary/w8a','multiclass/Sensorless']
def array(i):
 path=root/('libsvm'+str(i))
 raw=path.read_bytes()
 feed=bz2.decompress(raw)if targets[i].endswith('.bz2')else raw
 X,Y=load_svmlight_file(io.BytesIO(feed),dtype=np.float32)
 assert X.shape[1]<=400
 x=X.toarray()
 sel=np.unique(x,axis=0,return_index=True)[1]
 y=(Y>5 if i==5 else Y==Y.max()).astype(float)
 assert np.ptp(y)==1 and np.isfinite(x).all()
 return x[sel],y[sel],hashlib.sha256(raw).hexdigest()
if __name__=='__main__':
 out=[]
 for i,t in enumerate(targets):
  url='https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/'+t
  path=root/('libsvm'+str(i))
  try:
   if not path.exists():
    raw=grab(url,cap=65000000)
    with path.open('xb')as f:f.write(raw)
   a,y,h=array(i)
   row=dict(k=i,url=url,n=len(y),d=a.shape[1],h=h,ok=int(len(y)>=14848),state='ok')
  except Exception as ex:row=dict(k=i,url=url,n=0,d=0,h='',ok=0,state=str(ex)[:120])
  print(row,flush=True);out.append(row)
 put('getout0',out)
