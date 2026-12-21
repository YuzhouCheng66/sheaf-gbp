"""Rerun public teacher experiments on a compute allocation, outside this archive."""
import argparse,csv,os,subprocess,sys,shutil,hashlib
from pathlib import Path
base=Path(__file__).resolve().parent
def start(script,args,env,wd):
 return subprocess.Popen([sys.executable,'-B',str(base/'shift/src'/(script+'.py')),*map(str,args)],env=env,cwd=wd)
def main():
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('directory',type=Path,help='New folder for scratch and result files')
 parser.add_argument('--workers',type=int,default=1,choices=range(1,11))
 parser.add_argument('--judges',type=Path,help='Optional local judges-verdict Space snapshot directory')
 parser.add_argument('--fresh',action='store_true',help='Also rerun the six additional tasks. Requires public LIBSVM access.')
 parser.add_argument('--source',type=Path,help='Optional directory containing original LIBSVM files as libsvm0 through libsvm5')
 args=parser.parse_args()
 wd=args.directory.resolve()
 if wd==base or wd.is_relative_to(base):raise ValueError('Choose a new directory outside the archived files')
 wd.mkdir(parents=True,exist_ok=False)
 out=wd/'results/shift';out.mkdir(parents=True)
 env=os.environ.copy()
 for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:env[k]='1'
 def run(study,*params):
  for j in range(0,10,args.workers):
   procs=[start(study,[x,10,*params],env,wd)for x in range(j,min(10,j+args.workers))]
   codes=[proc.wait()for proc in procs]
   if any(codes):raise RuntimeError((study,j,codes))
  print('Finished',study,*params,flush=True)
 if args.source:
  data=wd/'private/kelp';data.mkdir(parents=True)
  for k in range(6):shutil.copyfile(args.source/('libsvm'+str(k)),data/('libsvm'+str(k)))
 if start('kelpgetout',[],env,wd).wait():raise RuntimeError('LIBSVM acquisition failed')
 def keys(root):
  with (root/'kelp-getout0.csv').open()as f:return [tuple(r[k]for k in ['k','h','n','ok'])for r in csv.DictReader(f)]
 if keys(out)!=keys(base/'results/shift'):raise RuntimeError('Inputs differ from published hashes or counts')
 for script in ('fernbase','fernscore','fernstream','fernlocal','fernguard','fernframe'):run(script)
 run('fernnet',0,'views');run('fernnet',24,'bags')
 if args.fresh:
  for i in range(6):
   if start('ferninput',[i,6],env,wd).wait():raise RuntimeError(('input',i))
  def digestlist(d):
   return [next(csv.DictReader((d/('fern-input%d.csv'%i)).open()))['sha']for i in range(6)]
  if digestlist(out)!=digestlist(base/'results/shift'):raise RuntimeError('Additional dataset hashes differ')
  run('fernconfirm')
  run('fernmix')
  run('fernsweep')
  run('fernprice')
 if args.judges:
  repo=wd/'private/kelp/spaces/nvidia/judges-verdict'
  for name in ['kelp-verdict0.csv','kelp-reserve0.csv']:
   shutil.copyfile(base/'results/shift'/name,out/name)
   for r in csv.DictReader((out/name).open()):
    if not r['file'].endswith('trial1.json'):continue
    path=Path(r['file']);assert not path.is_absolute()and '..'not in path.parts
    with (args.judges/path).open('rb')as f:
     assert hashlib.file_digest(f,'sha256').hexdigest()==r['digest']
    (repo/path).parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(args.judges/path,repo/path)
  run('fernvote')
 print('Results in',out)
if __name__=='__main__':main()
