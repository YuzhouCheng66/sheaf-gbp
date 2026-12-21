"""Check partition and ordered-column LP certificates using rational arithmetic."""
from collections import Counter
from fractions import Fraction as F
from itertools import combinations
from math import factorial
from check_followups import check
from clutter import orbits,partitions,integral,verify


def run():
    db=check('clut')['clutter']
    assert len(db)==175
    for n in range(2,6):
        fam=orbits(n)
        assert len(partitions(n))==[0,1,2,5,15,52][n]
        assert len(set(partitions(n)))==len(partitions(n))
        rows=[v for v in db if v['n']==n]
        assert len(rows)==len(fam)
        assert {tuple(v['H']):v['count'] for v in rows}==fam
        counts=Counter()
        for row in rows:
            H=tuple(row['H'])
            assert all(u&v not in (u,v) for u,v in combinations(H,2))
            assert factorial(n)%row['count']==0
            verify(n,H,row)
            assert row['integer']==integral(n,H)
            assert F(row['value'])==F(row['lower'])<=row['integer']
            counts['strict']+=F(row['value'])<row['integer']
            counts['labeled_strict']+=row['count']*(F(row['value'])<row['integer'])
            counts['outside_root']+=not any(all(z>>i&1 for z in H) for i in range(n))
            counts['beyond_three']+=max(z.bit_count() for z in H)>3 and not any(
                all(z>>i&1 for z in H) for i in range(n))
        print(n,len(fam),sum(fam.values()),dict(counts))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Enable assertions')
    run()
