"""Execute only on an allocated CPU node. Reconstruct selected components in a fresh directory."""
from pathlib import Path
import os,subprocess,hashlib,sys,shutil
base=Path(__file__).resolve().parent
if len(sys.argv)!=3 or sys.argv[2] not in ['gaussian','data','wearable','all']:
 raise SystemExit('Usage: python3 -B replay.py /absolute/new/work [gaussian|data|wearable|all]')
w=Path(sys.argv[1]);mode=sys.argv[2]
assert __debug__ and w.is_absolute()
w=w.resolve()
assert not w.is_relative_to(base) and not base.is_relative_to(w)
os.umask(0o077)
for s in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[s]='1'
if mode!='wearable':
 w.mkdir(exist_ok=False,parents=True)
 for name in ['results/shift','private/field','private/ic','private/ia','private/jo']:(w/name).mkdir(parents=True)
 shutil.copytree(base/'shift',w/'shift')
os.chdir(w)
def check(p):
 for rec in p.read_text().splitlines():
  d,path=rec.split(None,1)
  with open(path,'rb')as f:assert hashlib.file_digest(f,'sha256').hexdigest()==d,path
def run(mod,*args):
 print(mod,*args,flush=True)
 subprocess.run([sys.executable,'-Bu','shift/src/'+mod+'.py',*map(str,args)],check=True)
if mode in ('data','all'):
 src=base.parent/'feedback'
 shutil.copytree(src/'shift',w/'shift',dirs_exist_ok=True)
 for name in ['ikfetch','ikdata','fieldget','fieldarchive']:run(name)
 check(src/'results/shift/field-raw.sha256')
 for i in range(9):run('fielddata',i,9)
 check(base/'shift/field-input.sha256')
def many(mod,n):
 for i in range(n):run('whisper'+mod,i,n)
if mode in ('gaussian','all'):
 many('low',12);many('calc',3);many('digital',8);many('recode',8)
if mode in ('wearable','all'):
 check(base/'shift/field-input.sha256')
 for mod,n in [('wear3',9),('cross',11),('net',12),('xnet',11),('pair',10),('prune',10),('route',10)]:many(mod,n)
