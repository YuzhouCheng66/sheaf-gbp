"""Rebuild only the two public student datasets and score tables in a new folder.
CPU training, public downloads. Use an allocated compute node. Does not submit jobs.
"""
import argparse,csv,os,subprocess,sys
from pathlib import Path
base=Path(__file__).resolve().parent
def start(script,args,env,wd):
 return subprocess.Popen([sys.executable,'-B',str(base/'shift/src'/('kelp'+script+'.py')),*map(str,args)],env=env,cwd=wd)
def main():
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('directory',type=Path,help='New folder for scratch and result files')
 parser.add_argument('--workers',type=int,default=1,choices=range(1,11))
 parser.add_argument('--study',default='both',choices=['uci','external','both'])
 args=parser.parse_args()
 wd=args.directory.resolve()
 if wd==base or wd.is_relative_to(base):raise ValueError('Choose a new directory outside the archived files')
 wd.mkdir(parents=True,exist_ok=False)
 out=wd/'results/shift';out.mkdir(parents=True)
 env=os.environ.copy()
 for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:env[k]='1'
 for group,fetch,fields,runs in [('uci','uci',['k','sha'],['mlp','cost']),('external','getout',['k','h','n','ok'],['out'])]:
  if args.study not in ['both',group]:continue
  print(group,'acquiring public inputs',flush=True)
  if start(fetch,[],env,wd).wait():raise RuntimeError(fetch+' acquisition failed')
  def keys(root):
   path=root/('kelp-'+fetch+'0.csv')
   with path.open()as f:return [tuple(row[k]for k in fields)for row in csv.DictReader(f)]
  if keys(out)!=keys(base/'results/shift'):raise RuntimeError('Inputs differ from published hashes or counts')
  for task in runs:
   for j in range(0,10,args.workers):
    procs=[start(task,[x,10],env,wd)for x in range(j,min(10,j+args.workers))]
    codes=[proc.wait()for proc in procs]
    if any(codes):raise RuntimeError((task,j,codes))
   print('Finished',task,'see',out,flush=True)
if __name__=='__main__':main()
