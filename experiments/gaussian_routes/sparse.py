"""Direct sparse certificates for the 12-cell rank problem."""
from fractions import Fraction as F
import json,sys,time
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix,hstack,vstack
from exact_basis import recover
from four import FULL,verify,objective,matrix


def direct(q):
    obj=objective(q)
    c=np.array([obj[i] for i in range(1,FULL)])
    target=q[-1]+6*q[0]
    start=time.monotonic()
    for seed in range(3):
        weights=np.ones(A.shape[1]) if not seed else 1+np.random.default_rng(seed).random(A.shape[1])
        lp=linprog(weights,A_eq=A,b_eq=np.r_[-c,-target],method='highs-ipm',
                   options={'time_limit':170.,'presolve':False})
        print('status',lp.status,lp.nit,'seconds',time.monotonic()-start,flush=True)
        if not lp.success:return None
        support=np.flatnonzero(lp.x[:-1]>1.e-8)
        cert={int(i):str(F(float(lp.x[i])).limit_denominator(1000000)) for i in support}
        try:
            lower=verify(q,cert)
            assert lower>=q[-1]
            return dict(q=q,certificate=cert,lower=str(lower))
        except AssertionError:
            print('rounding',len(support),min(lp.x[support]),flush=True)
        try:
            x=recover(A,np.r_[-c,-target],lp.x)
            cert={i:str(value) for i,value in x.items() if i!=A.shape[1]-1}
            lower=verify(q,cert)
            assert lower>=q[-1]
            print('exact seconds',time.monotonic()-start,'max digits',max(map(len,cert.values())),flush=True)
            return dict(q=q,certificate=cert,lower=str(lower))
        except ValueError as error:
            print('recovery failed',error,flush=True)


if __name__=='__main__':
    W,b=matrix()
    C=vstack((W.T,csr_matrix([b]))).tocsr()
    A=hstack((C,csr_matrix(np.r_[np.zeros(FULL-1),1][:,None]))).tocsr()
    kept=json.loads(Path('price.json').read_text())['kept']
    Path('cache').mkdir(exist_ok=True)
    if sys.argv[1]=='test':indices=[31,22,58,91]
    else:indices=range(int(sys.argv[1]),len(kept),12)
    for idx in indices:
        q=kept[idx]
        path=Path('cache')/('_'.join(map(str,q))+'.txt')
        if path.exists():continue
        print(idx,q,flush=True)
        row=direct(q)
        if row is not None:
            path.write_text(json.dumps(row))
            print('passed',idx,len(row['certificate']),flush=True)
        else:print('miss',idx,flush=True)
