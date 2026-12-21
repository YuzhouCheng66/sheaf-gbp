"""Verify each certificate without rerunning a linear optimizer."""
from check_followups import check
from fractions import Fraction as F
from collections import Counter
import entropy


def run():
    data=check('entropy')['entropy']
    totals=Counter()
    for (name,n,E,A),row in zip(entropy.cases(),data,strict=True):
        assert name==row['case'] and n==row['n']
        assert [list(e) for e in E]==row['edges'] and sorted(A)==row['active']
        entropy.verify(row)
        tight=F(row['lower'])==F(row['lp'])
        strict=F(row['lp'])<row['steiner']
        totals[n,len(A),tight,strict]+=1
        if not tight:
            print('gap',n,E,row['lower'],row['lp'])
    print('cases',len(data),'counts by n,k,tight,strict',dict(totals))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Enable assertions')
    run()
