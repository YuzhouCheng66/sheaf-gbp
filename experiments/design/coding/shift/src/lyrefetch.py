from pathlib import Path
import hashlib,zipfile,urllib.request,csv,time
dest=Path('private/lyre');dest.mkdir(exist_ok=True,parents=True)
def get(code,key,fname):
 path=dest/(code+'.zip')
 url='https://anl.app.box.com/shared/static/'+key
 for i in range(3):
  try:
   data=path.read_bytes()if path.exists()else urllib.request.urlopen(url,timeout=70).read(250000000)
   import io
   with zipfile.ZipFile(io.BytesIO(data))as z:
    h=z.getinfo(fname)
    assert 10000<h.file_size<500000000
    val=z.read(h)
    assert val[:6]==b'\x93NUMPY'
   if not path.exists():path.write_bytes(data)
   return [code,hashlib.sha256(data).hexdigest(),fname,hashlib.sha256(val).hexdigest()]
  except Exception as e:
   print(code,type(e).__name__,str(e)[:60]);time.sleep(2)
 return [code,'unavailable',fname,'']
with open('results/shift/lyre-source0.csv','x')as f:
 w=csv.writer(f);w.writerow(['district','zip_hash','file','digest'])
 for x in [('11','plgsv3te0akmqluiuqva34su60nn93c2','node_values.npy'),('12','7ealcaw862pm12sglyt5g71743eu7s5l','pems_node_values.npy')]:
  w.writerow(get(*x))
