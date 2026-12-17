"""Small finite routing checks with query-specific leaves and exact integer scores."""
from itertools import permutations,combinations,product
from math import comb,factorial
from collections import Counter,defaultdict
from fractions import Fraction
from enumerate_bridge import partition,offsets,audit_histogram
from pathlib import Path
import argparse,csv
def run(n,d,b,mode):
    m=min(n,d*(1<<b))
    blocks=partition(n,m)
    block={y:r for r,ys in enumerate(blocks) for y in ys}
    good=Counter()
    # For each fixed column set, group hit maps by unordered row image.
    maps=defaultdict(set)
    for p in permutations(range(n)):
        data=[offsets(p,z) for z in blocks]
        hits=[]
        for y in range(n):
            if mode=='block':
                leaf=block[y]//d
                slots=range(leaf*d,min((leaf+1)*d,m))
                best=max((data[r][0][i]+(2*i*y if block[y]==r else -10*n*n),-i)
                         for r in slots for i in range(n))
            else:
                leaf=0
                for h in range(b):
                    who=(leaf+h+int(mode=='right'))%2
                    bit=(y+leaf*y+h)%2 if who else (p[(h+leaf)%n]+h)%2
                    leaf=2*leaf+bit
                best=max((((i+2)*(r+1)+p[(i+leaf+r)%n]*(3+leaf))%13+
                          ((y+leaf+3)*(i+r+2)+r*y)%11,-i)
                         for r in range(d) for i in range(n))
            if -best[1]==p[y]:hits.append(y)
        if mode=='block':assert hits==sorted(y for a,S in data for y in S)
        good[len(hits)]+=1
        for k in range(1,len(hits)+1):
            for Y in combinations(hits,k):
                values=tuple(p[j] for j in Y)
                maps[Y,tuple(sorted(values))].add(values)
    D=d*(1<<b)
    assert all(len(v)<=D**len(Y) for (Y,I),v in maps.items())
    for k in range(1,n+1):
        assert sum(comb(j,k)*count for j,count in good.items())*factorial(k)<=factorial(n)*comb(n,k)*D**k
    z=audit_histogram(n,D,good)
    if mode=='block':
        assert z['accuracy']**2>=Fraction(m*m*(n//m),n*n)
        if D>=n:assert good[n]==factorial(n)
    return dict(n=n,width=d,bits=b,mode=mode,accuracy=z['accuracy'],tables=factorial(n),groups=len(maps))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--out',default='theory/finite')
    path=Path(a.parse_args().out);path.mkdir(parents=True,exist_ok=True)
    rows=[run(*x) for x in product(range(1,7),[1,2],[1,2,3],['block','left','right'])]
    with (path/'interactive.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
    print('PASS interactive cases',len(rows),'table-runs',sum(r['tables'] for r in rows))
