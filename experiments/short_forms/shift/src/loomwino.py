"""Inspect only public file layout and benchmark key alignment. No model fitting."""
import tarfile,csv,hashlib,urllib.request,shutil
from pathlib import Path
P=Path('private/loom')
with tarfile.open(P/'meta.tgz','r|gz') as t:
 for m in t:
  if m.name in ('benchmark-data/winogrande.csv','benchmark-data/winogrande_prompts.csv') and m.isfile():
   p=P/Path(m.name).name
   if not p.exists():
    with t.extractfile(m) as f,p.open('xb') as g:shutil.copyfileobj(f,g)
   with p.open()as g:
    rd=csv.reader(g);h=next(rd);v=next(rd)
    print(p.name,h,len(v),[len(a) for a in v])
p=P/'answers.parquet'
if not p.exists():
 with urllib.request.urlopen('https://huggingface.co/datasets/allenai/winogrande/resolve/main/winogrande_xl/validation-00000-of-00001.parquet',timeout=100)as f,p.open('xb')as g:shutil.copyfileobj(f,g)
assert hashlib.sha256(p.read_bytes()).hexdigest()=='f9d914d1818c0aba98cabdf8af2bc4bd943c462b9c5e7062647e05c2ce3315d1'
with Path('results/shift/loom-wino.csv').open('x')as f:
 w=csv.writer(f);w.writerow(['file','bytes'])
 for p in (P/'winogrande.csv',P/'winogrande_prompts.csv',p):w.writerow([p.name,p.stat().st_size])
