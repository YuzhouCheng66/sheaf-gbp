"""Recreate the new studies from pinned public tables on Linux.
Use a new scratch directory, Python 3.11+, NumPy, SciPy, PyArrow and g++.
The run requires network access. The --panels option only needs xRouteBench.
"""
import argparse,csv,os,sys,subprocess,shutil,math
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
def main():
 a=argparse.ArgumentParser(description=__doc__)
 a.add_argument("directory",type=Path)
 a.add_argument("--workers",type=int,choices=range(1,11),default=1)
 a.add_argument("--plan",action="store_true",help="print execution order without creating files or downloading data")
 a.add_argument("--panels",action="store_true",help="four-model experiments and LPs only")
 o=a.parse_args()
 if sys.version_info<(3,11)or not __debug__:a.error('use Python >=3.11 with assertions')
 base=Path(__file__).resolve().parent
 if not (base/'shift').exists():base=base.parent
 d=o.directory.resolve()
 env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',PYTHONPATH=str(d/'shift/src'),LINDEN_SO=str(d/'linden.so'))
 def run(*cmd):
  if o.plan:print(*cmd)
  else:subprocess.run(cmd,env=env,cwd=d,check=True)
 def py(script,*args):run(sys.executable,'-Bu',script,*map(str,args))
 def src(name,*args):py('shift/src/'+name+'.py',*args)
 def build(*names):run('g++','-std=c++17','-O3','-shared','-fPIC',*('shift/src/linden'+n+'.cpp' for n in names),'-o',env['LINDEN_SO'])
 def shards(kind,n,*prefix,add_n=True):
  def job(i):src('linden'+kind,*prefix,i,*([n]if add_n else []))
  with ThreadPoolExecutor(max_workers=o.workers)as pool:list(pool.map(job,range(n)))
 if not o.plan:
  d.mkdir(parents=True,exist_ok=False)
  for key in ('channel','private','results/shift'):(d/key).mkdir(parents=True)
  shutil.copytree(base/'shift',d/'shift')
  shutil.copyfile(base/'channel/lindenverify.py',d/'channel/lindenverify.py')
 src('pgxget')
 if not o.plan:
  # Compare all names and hashes independently of the upstream API listing order.
  name='results/shift/pg-xdata.sha256'
  if sorted((d/name).read_text().splitlines()) != sorted((base/name).read_text().splitlines()):
   raise RuntimeError('xRouteBench file inventory differs from the deposited snapshot')
 if not o.panels:
  src('lindenget');src('prisminputs','--download')
  build('','base')
  for key,n in [('prompt',8),('tab',10),('route',3)]:shards('run',n,key)
  shards('check',6)
  build('step','base');shards('step',10)
  build('','cdf');src('lindencdf')
  py('channel/lindenverify.py','summary')
  build('fast','step','base');shards('fast',6)
 src('lindenjoint');shards('gate',6,add_n=False)
 build('long');shards('long',6,add_n=False)
 src('lindenlp');src('lindenblind')
 if o.plan:return
 def rows(p):
  with p.open()as f:return list(csv.DictReader(f))
 def tb(root):return root/'results/shift'
 def indexed(root,tag,keys):
  raw=[r for p in sorted(tb(root).glob('linden-'+tag+'.csv'))for r in rows(p)]
  out={tuple(r[k]for k in keys.split()):r for r in raw}
  assert len(raw)==len(out)>0
  return out
 for tag,keys,fields in [('stats0','group lam method task','gain mse wait bill tokens'),('joint0','task subset','bothA bothB weightedA weightedB oracle'),('gate?','task subset eps','accepted cut mse delay'),('aligned0','n','eps adverse'),('fast?','group lam mode task','changed'),('mixed?','task subset eps','accepted acceptedmix mse delay'),('long?','task subset b','mse delay lastmse'),('opt0','mode case','c1 c2'),('blind0','mode case','c1 c2')]:
  if o.panels and tag in ('stats0','fast?'):continue
  gold=indexed(base,tag,keys);trial=indexed(d,tag,keys)
  assert gold.keys()==trial.keys(),tag
  for key in gold:
   for f in fields.split():
    if tag in ('opt0','blind0') and key[1]=='sum':
     # The split can change with the LP basis. Compare the objective.
     assert math.isclose(sum(float(gold[key][g]) for g in ('c1','c2')),
                         sum(float(trial[key][g]) for g in ('c1','c2')),abs_tol=2e-8,rel_tol=1e-7),(tag,key)
     break
    assert math.isclose(float(gold[key][f]),float(trial[key][f]),abs_tol=2e-8,rel_tol=1e-7),(tag,key,f)
  print(tag,len(gold),'rows agree on',fields)
if __name__=='__main__':main()
