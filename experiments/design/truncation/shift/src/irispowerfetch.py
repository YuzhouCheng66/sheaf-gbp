from iriscommon import *
import urllib.request
rows=[]
for j in (1,2):
 url='https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh%d.csv'%j
 p=Path('private/iris/ETTh%d.csv'%j)
 for attempt in range(4):
  try:
   raw=p.read_bytes()if p.exists()else urllib.request.urlopen(url,timeout=40).read(6000000)
   assert b'HUFL' in raw[:150]and raw.count(b'\n')>12000
   if not p.exists():
    with p.open('xb')as f:f.write(raw)
   break
  except Exception:
   if attempt==3:raise
   time.sleep(2)
 rows.append(dict(panel=j,url=url,size=len(raw),sha=hashlib.sha256(raw).hexdigest()))
puti('powerget0',rows)
