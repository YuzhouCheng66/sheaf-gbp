"""Common CSV helpers for aggregate checks. Standard library only."""
import csv,io,math,sys,hashlib,statistics as st
from pathlib import Path
from collections import defaultdict,Counter
if not __debug__:raise RuntimeError("Enable assertions")
root=Path("results/shift")
def path(t):return root/(t+'.csv')
def read(t):
 with path(t).open() as f:return list(csv.DictReader(f))
def mean(L,k):return st.mean(float(z[k]) for z in L)
def check(x,y):
 assert math.isclose(float(x),float(y),rel_tol=1.e-9,abs_tol=1.e-12),(x,y)
def save(name,L):
 assert L
 b=io.StringIO();w=csv.DictWriter(b,fieldnames=L[0]);w.writeheader();w.writerows(L)
 if '--write' in sys.argv:path(name).write_bytes(b.getvalue().encode())
 else:
  H=read(name);assert len(H)==len(L)
  for x,y in zip(H,L):
   assert set(x)==set(y)
   for k,v in y.items():
    if isinstance(v,float):check(x[k],v)
    else:assert str(v)==x[k],(k,x[k],v)
