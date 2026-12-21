"""Recompute each policy and both all-signal lower bounds in a clean directory."""
from pathlib import Path
import csv,subprocess as sp,sys,tempfile,shutil,concurrent.futures as futures
assert __debug__
here=Path(__file__).resolve()
base=here.parent if (here.parent/'results/shift').is_dir() else here.parents[2]
with tempfile.TemporaryDirectory(prefix="prefix-replay-")as name:
 d=Path(name)
 for src in ['shift/src/atriumcert.py','shift/src/atriumrecheck.py','shift/src/atriumverify.cpp']+['results/shift/atrium-'+k+str(i)+'.csv' for k in ['cert','primal'] for i in range(8)]:
  dest=d/src;dest.parent.mkdir(exist_ok=True,parents=True)
  shutil.copyfile(base/src,dest)
 exe=d/'price'
 sp.run(['g++','-O3','-std=c++17','-fsanitize=signed-integer-overflow','-fno-sanitize-recover=all','shift/src/atriumverify.cpp','-o',exe],cwd=d,check=True)
 def verify(i):
  a=sp.run([sys.executable,'-E','-s','-S','-B','shift/src/atriumrecheck.py',str(i),'8'],cwd=d,check=True,stdout=sp.PIPE)
  b=sp.run([exe,'5620'],input=a.stdout,cwd=d,check=True,stdout=sp.PIPE)
  assert b.stdout==(base/f'results/shift/atrium-check{i}.csv').read_bytes()
  ret=list(csv.DictReader(b.stdout.decode().splitlines()))
  assert sorted(int(r['idx'])for r in ret)==list(range(i,241,8))
  return sum(int(r['boxes'])for r in ret)
 with futures.ThreadPoolExecutor(max_workers=int(sys.argv[1])if len(sys.argv)>1 else 1)as executor:
  total=sum(executor.map(verify,range(8)))
 assert total==16813171
 print('policies,intervals,boxes,public_min,explicit_min')
 print('705,241,%s,.562,.4198'%total)
