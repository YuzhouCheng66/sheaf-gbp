"""Download source archives on CX3. Check exact public blob identity before use."""
import urllib.request, csv,hashlib,numpy as np,time
from pathlib import Path
root=Path('private/jo');root.mkdir(exist_ok=True,parents=True)
rev='9c2e19b98c4cedf1f35214d8789685b6381b3aad'
rows=[]
for key,n,t,digests in [('04',307,16992,['2569623e29fa9685ae230246a20f31741ee6cf01','a1a39eac4b86963b1ac22874fd1cc693eb642cd2']),('08',170,17856,['cf11bea3ff4229d2d900fdcf1085828d25429c88','f5f3e84a00417573aa8487fe1e9e8cd13c6026c8'])]:
 for ext,digest in zip(('csv','npz'),digests):
  file=f'PEMS{key}.{ext}';out=root/file
  for v in (rev,'main',rev):
   url=f'https://raw.githubusercontent.com/guoshnBJTU/ASTGNN/{v}/data/PEMS{key}/{file}'
   try:
    data=out.read_bytes() if out.exists() else urllib.request.urlopen(url,timeout=100).read()
    assert hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()==digest
    if not out.exists():out.write_bytes(data)
    break
   except Exception as e:print(file,str(e)[:90]);time.sleep(2)
  else:raise RuntimeError(file)
  rows.append(dict(file=file,url=url,sha256=hashlib.sha256(data).hexdigest(),blob=digest,bytes=len(data)))
 x=np.load(out,allow_pickle=False)['data']
 print(key,x.shape,x.dtype)
 assert x.shape==(t,n,3)
 for i in range(3):
  y=x[:288*32,:,i]
  print('source only',i,np.nanpercentile(y,[0,1,50,99,100]),'zero',np.mean(y==0),'constant',np.sum(np.ptp(y,axis=0)==0))
 print('all nonfinite',np.sum(~np.isfinite(x)),flush=True)
with open('results/shift/jo-source.csv','x',newline='') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
