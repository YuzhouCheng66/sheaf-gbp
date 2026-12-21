from loom2core import *
import hashlib,urllib.request,io
rev='f1346c38c415abfc98626dd82450f49a57033603'
files={'ATT-LTE-driving-2016.up':'337710b61831358605e61bb61729f62452704e19','ATT-LTE-driving.up':'65ed203dd5c348e3f9ffe1c050b760ed1749553b','TMobile-LTE-driving.up':'08944aed62004a240f0c8ca4f5e730207442f83c','TMobile-LTE-short.up':'1c69367c8b5c768748dccd2b665a6343d4fcc5ee','TMobile-UMTS-driving.up':'bd96a982ef72c89d0bbca47d9cdbf6e078a14195','Verizon-EVDO-driving.up':'643259c9cab1954a135503bc1e4faa1152fb29b9','Verizon-LTE-driving.up':'b4ca49ef2a5a8d2e21162aaaf02b12d80f0f17e0','Verizon-LTE-short.up':'5a76951f4dffe10cee55380ad227f705cf61723f'}
rows=[];src=[]
for file,h in files.items():
 out=Path('private/loom2')/file
 for c in [rev,'master',rev]:
  try:
   url='https://raw.githubusercontent.com/ravinet/mahimahi/'+c+'/traces/'+file
   data=out.read_bytes() if out.exists() else urllib.request.urlopen(url,timeout=40).read()
   assert hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()==h
   if not out.exists():out.write_bytes(data)
   break
  except Exception as e:print(file,str(e)[:80],flush=True)
 else:raise RuntimeError(file)
 ts=np.loadtxt(io.BytesIO(data),dtype=np.int64)
 assert np.all(np.diff(ts)>=0)
 src.append(dict(file=file,source=url,sha256=hashlib.sha256(data).hexdigest(),n=len(ts),ms=ts[-1]))
 for ms in [5,20,100]:
  K=np.bincount(ts//ms)[:-1].clip(max=64);split=len(K)//2
  for j,x in enumerate((K[:split],K[split:])):
   tab=np.bincount(x[:-1]*65+x[1:],minlength=65*65).reshape(65,65)
   assert tab.sum()==len(x)-1
   for i,t in zip(*np.nonzero(tab)):
    rows.append(dict(trace=file,ms=ms,test=j,previous=i,k=t,n=int(tab[i,t])))
 print(file,len(ts),flush=True)
save('trace',rows);save('uplink',src)
