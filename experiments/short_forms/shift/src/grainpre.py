"""Header, item range, source overlap only. Ignore response values."""
from pathlib import Path
import csv,io,tarfile
P=Path('private/grain');P.mkdir(exist_ok=True)
target={x+y+'.csv' for x in ('arc','gsm8k') for y in ('','_prompts')}
with tarfile.open('private/loom/meta.tgz','r|gz')as tar:
 for e in tar:
  if e.name.removeprefix('./') not in {'benchmark-data/'+q for q in target}:continue
  f=Path(e.name).name
  assert e.isfile() and 0<e.size<410000000
  with tar.extractfile(e) as a,(P/f).open('xb')as b:
   for x in iter(lambda:a.read(1024**2),b''):b.write(x)
  assert (P/f).stat().st_size==e.size
  target.remove(f)
  if not target:break
assert not target
out=[];sources=[]
for tag in ['arc','gsm8k']:
 names=set();ids=set();sizes=0
 with (P/(tag+'.csv')).open()as f:
  r=csv.reader(f);h=next(r);print(tag,h[:5])
  for row in r:names.add(row[0]);ids.add(int(row[1]));sizes+=1
 with (P/(tag+'_prompts.csv')).open()as f:
  r=csv.reader(f);q=next(r);print(q[:4])
  prompts={int(z[0])for z in r}
 sources.append(names)
 print(tag,len(names),len(ids),min(ids),max(ids),len(prompts),len(ids-prompts))
 out.append([tag,len(names),len(ids),min(ids),max(ids),sizes,len(prompts),len(ids-prompts),' '.join(h),' '.join(q)])
with Path('results/shift/grain-pre.csv').open('x')as f:
 w=csv.writer(f);w.writerow('tag models items first last records prompts unmatched headers keys common'.split())
 for row in out:w.writerow(row+[len(set.intersection(*sources))])
