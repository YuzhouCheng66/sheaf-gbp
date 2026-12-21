"""Run only inside a separate compute allocation. Default command prints guidance."""
from pathlib import Path
import os,sys,subprocess,shutil,hashlib,shlex
here=Path(__file__).resolve().parent
if len(sys.argv)!=3 or sys.argv[2] not in ('prepare','core','views'):
 raise SystemExit('Usage: python3 -B replay.py /absolute/new/path [prepare|core|views]')
work=Path(sys.argv[1])
assert work.is_absolute()
work=work.resolve()
assert not work.is_relative_to(here) and not here.is_relative_to(work)
mode=sys.argv[2]
os.umask(0o077)
if mode=='prepare':
 work.mkdir(exist_ok=True,parents=True)
 assert not list(work.iterdir())
 shutil.copytree(here/'shift',work/'shift')
 for p in ['results/shift','private','private/field','private/ic','private/ia','private/jo']:(work/p).mkdir(parents=True)
 print('On allocated compute node run',shlex.quote(sys.executable),shlex.quote(str(here/'replay.py')),shlex.quote(str(work)),'core')
 print('Optional after providing files matching shift/grove-input.sha256 run',shlex.quote(sys.executable),shlex.quote(str(here/'replay.py')),shlex.quote(str(work)),'views')
 raise SystemExit
os.chdir(work)
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
def run(name,*a):
 print(name,*a,flush=True)
 subprocess.run([sys.executable,'-Bu','shift/src/'+name+'.py',*map(str,a)],check=True)
def check(path):
 for line in Path(path).read_text().splitlines():
  h,f=line.split('  ',1)
  with open(f,'rb')as a:assert hashlib.file_digest(a,'sha256').hexdigest()==h,f
def shards(name,n):
 for i in range(n):run('field'+name,i,n)
if mode=='views':
 check('shift/grove-input.sha256')
 shards('switch',12)
else:
 run('ikfetch');run('ikdata');run('fieldget');run('fieldarchive')
 check(here/'results/shift/field-raw.sha256')
 shards('data',9)
 check('shift/field-input.sha256')
 for name,n in [('fit',6),('net',9),('extra',6),('cover',3),('flags',6),('joint',2),('fast',6),('rank',3),('big',9),('sweep',3),('ramp',8),('cut',8),('nest',8)]:
  shards(name,n)
