from kelpcatalog import *
import zipfile,io
urls=['372/htru2','159/magic+gamma+telescope','264/eeg+eye+state','471/electrical+grid+stability+simulated+data']
def load(k):
 path=root/('uci'+str(k)+'.zip')
 url='https://archive.ics.uci.edu/static/public/'+urls[k]+'.zip'
 if not path.exists():
  b=grab(url)
  assert b.startswith(b'PK')
  with path.open('xb')as f:f.write(b)
 b=path.read_bytes();z=zipfile.ZipFile(io.BytesIO(b))
 return z,dict(k=k,sha=hashlib.sha256(b).hexdigest(),url=url,files='|'.join(z.namelist()))
if __name__=='__main__':
 m=[]
 for k in range(4):
  z,r=load(k)
  m.append(r);print(r['files'],flush=True)
 put('uci0',m)
