"""Independent enumeration and optional reduction of projected price directions."""
from fractions import Fraction as F
from pathlib import Path
import json
import numpy as np
from scipy.optimize import linprog

from check_cone import configure,flags,regenerate,orbit
configure(True)
projected=set()
count=0
for flag in flags():
    R=regenerate(flag)
    count+=len(R)
    for r in R:
        projected.add(r[:13]+(r[13]+2*r[14]+3*r[15],))
queries=sorted({min(orbit(q)) for q in projected if q[-1]})
print('Regeneration',count,len(projected),len(queries),sum(q[0]==0 for q in queries),flush=True)

# Is the orbit's inequality implied by other rays after projection?
def reduce(q,others):
    B=np.array(others).T
    w=linprog(np.ones(len(others)),A_eq=B,b_eq=q,method='highs')
    if not w.success:return None
    nz=[(others[i],F(float(x)).limit_denominator(10000)) for i,x in enumerate(w.x) if x>1.e-8]
    assert all(sum(x*t[i] for t,x in nz)==v for i,v in enumerate(q))
    return [(a,str(b)) for a,b in nz]


kept=set(projected)
dropped=[]
for q in queries:
    equiv=set(orbit(q))
    weights=reduce(q,sorted(kept-equiv))
    if weights is None:continue
    kept-=equiv
    dropped.append((q,weights))
remaining=sorted({min(orbit(q)) for q in kept if q[-1]})
print('remaining',len(remaining),'eliminated',len(dropped),flush=True)
Path('price.json').write_text(json.dumps(dict(kept=remaining,dropped=dropped))+'\n')
