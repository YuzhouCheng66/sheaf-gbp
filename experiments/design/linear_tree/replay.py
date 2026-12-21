"""Generate commands for a scratch replay, without executing them or fetching raw data."""
from pathlib import Path
import sys,shutil
src=Path(__file__).resolve().parent
dst=Path(sys.argv[1]).expanduser().resolve()
assert dst.is_absolute() and not dst.is_relative_to(src)
dst.mkdir(parents=True,exist_ok=True)
assert not list(dst.iterdir())
shutil.copytree(src/'shift',dst/'shift')
for g in ['private/branch','private/ia','private/jo','private/prism','private/quest','results/shift','logs']:(dst/g).mkdir(parents=True)
parts=dict(theory=[('frame2',10),('limit',1),('bits4',12),('rotate',12),('weak',12),('alloc',12),('robust',6)],windows=[('windows2',6),('wire',3),('learn',9),('digital',9),('stages',9)],robot=[('robot',8),('audit',4),('qr',4),('net',12),('strong',12),('trees',14)],panels=[('transfer',12),('urn',10),('analytic',6)],combined=[('leave',1),('shift',6),('radii',6)])
for stage,jobs in parts.items():
 lines=['#!/bin/bash','set -eu','export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1','export PYTHONPATH="$PWD/shift/src"']
 for name,n in jobs:
  code='shift/src/branch'+name+'.py'
  assert (dst/code).exists()
  lines.append('for i in $(seq 0 %d); do python3 -B %s "$i" %d; done'%(n-1,code,n))
 (dst/(stage+'.sh')).write_text('\n'.join(lines)+'\n')
print('Scripts in',dst)
print('Run from scratch on a compute node. No inputs downloaded. See README for order and prerequisites.')
