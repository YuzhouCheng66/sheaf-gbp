"""Replay public external trials in a fresh compute directory. Does not alter the evidence."""
import argparse,csv,os,subprocess,sys,shutil,hashlib
from pathlib import Path
base=Path(__file__).resolve().parent
def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('directory',type=Path)
 p.add_argument('--workers',type=int,default=1,choices=range(1,11))
 p.add_argument('--all',action='store_true',help='Also regenerate the older training cohorts and direction checks')
 p.add_argument('--source',type=Path,help='Optional original six LIBSVM data files for --all')
 args=p.parse_args();wd=args.directory.resolve()
 if wd.exists():raise FileExistsError(wd)
 env=os.environ.copy()
 for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:env[k]='1'
 def run(script,n=10,single=False,extra=()):
  for j in range(0,n,args.workers):
   procs=[subprocess.Popen([sys.executable,'-B',str(base/'shift/src'/(script+'.py')),str(i)]+([]if single else [str(n)])+list(extra),cwd=wd,env=env)for i in range(j,min(n,j+args.workers))]
   codes=[proc.wait()for proc in procs]
   if any(codes):raise RuntimeError((script,j,codes))
  print('Finished',script,flush=True)
 if args.all:
  cmd=[sys.executable,'-B',str(base.parent/'unlabelled/reproduce_students.py'),str(wd),'--workers',str(args.workers),'--fresh']
  if args.source:cmd.extend(['--source',str(args.source.resolve())])
  subprocess.run(cmd,env=env,check=True)
 out=wd/'results/shift';out.mkdir(exist_ok=True,parents=True)
 for tag in ['line','rate','rare','safe']:
  exe=wd/(tag if tag=='rare'else tag+'.so')
  subprocess.run([env.get('CXX','g++'),'-std=gnu++17','-O3']+([]if tag=='rare'else ['-fPIC','-shared'])+[str(base/('shift/src/larch'+tag+'.cpp')),'-o',str(exe)],check=True)
  env[tag.upper()+'_SO']=str(exe)
 for i in range(9):
  with (out/('larch-rare%d.csv'%i)).open('xb')as f:subprocess.run([str(wd/'rare'),str(i)],stdout=f,check=True)
 run('larchget',7,True)
 def digests(root):
  return sorted((r['url'],r['sha'])for f in root.glob('larch-get?.csv')for r in csv.DictReader(f.open()))
 if digests(out)!=digests(base/'results/shift'):raise RuntimeError('Snapshot mismatch')
 for study in ['larchexternal','larchextra','larchcap','larchpath','larchbudget']:run(study)
 env['TMPDIR']=str(wd)
 run('larchsafe',extra=('safe',));run('larchsafe',extra=('away',))
 run('larchiid',extra=('fit',));run('larchiid',extra=('cross',))
 if args.all:
  for study in ['irisbase','larchline','larchdiag','larchrate','larchdirection']:run(study)
 print('New trial outputs',out)
if __name__=='__main__':main()
