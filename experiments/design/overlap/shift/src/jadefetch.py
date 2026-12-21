import hashlib,csv,urllib.request,time
from pathlib import Path
root=Path('private/jade');root.mkdir(exist_ok=True)
u='https://data.open-power-system-data.org/time_series/2020-10-06/time_series_60min_singleindex.csv'
for rep in range(3):
 try:
  p=root/'opsd.csv'
  if p.exists():raw=p.read_bytes()
  else:
   with urllib.request.urlopen(u,timeout=110)as f:raw=f.read(170000000)
  assert 80000000<len(raw)<170000000 and b'utc_timestamp' in raw[:80],len(raw)
  if not p.exists():
   with p.open('xb')as f:f.write(raw)
  break
 except Exception:
  if rep==2:raise
  time.sleep(4)
head=raw.splitlines()[0].decode('utf-8-sig').strip().split(',')
fields=[i+'_load_actual_entsoe_transparency'for i in 'DE FR IT ES NL BE'.split()]
print(len(raw),[i for i in fields if i not in head],raw[-2500:].splitlines()[-1][:20])
assert all(i in head for i in fields)
with open('results/shift/jade-fetch0.csv','x')as g:
 w=csv.writer(g);w.writerow(['url','bytes','sha','count']);w.writerow([u,len(raw),hashlib.sha256(raw).hexdigest(),raw.count(b'\n')])
