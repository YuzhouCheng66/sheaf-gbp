"""Portable replay of the additional studies. Run inside a fresh data directory."""
from pathlib import Path
import os, sys, subprocess, hashlib
R=Path('results/shift')
for var in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[var]='1'
def check():
    for row in Path('shift/grove-input.sha256').read_text().splitlines():
        h,p=row.split('  ',1)
        assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h,p
    assert Path('results/shift/loom2-trace.csv').is_file()
def execute(name,*args):
    cmd=[sys.executable,'-B','-u','shift/src/grove'+name+'.py',*map(str,args)]
    print(*cmd,flush=True)
    subprocess.run(cmd,check=True)
jobs=[('base',9),('alloc',9),('fit2',12),('refit',12),('flag',9),('control',9),
      ('pool',9),('range',9),('stats',9),('time',4),('mechanism',6),('order',5),('identity',4),('narrow',5),('prior',5),('diag',1),('calibrate',5),('interval',5),('ipc',1)]
if sys.argv[1:]==['--check']:
    check()
    for name,n in jobs:
        p=Path('shift/src/grove'+name+'.py')
        compile(p.read_text(),str(p),'exec')
    print('Inputs, histogram and worker syntax checked.')
elif sys.argv[1:]==['--run']:
    check()
    assert not list(R.glob('grove-*.csv')),'use a fresh results directory'
    for name,n in jobs:
        for i in range(n):execute(name,i,n)
        if name=='narrow':
            assert hashlib.sha256(Path('private/groveh/uci447.zip').read_bytes()).hexdigest()=='24128aad2ee45eea7e6b63ebbd9992cdf25d0483a2cebefbfc13bc69079af1f2'
else:
    print('Use --check or --run. Workers, in order:')
    print(*jobs,sep='\n')
