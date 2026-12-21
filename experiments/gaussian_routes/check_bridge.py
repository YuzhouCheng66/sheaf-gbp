"""Regenerate bandwidth arithmetic, slopes and the rank-three control."""
from check_followups import check
from bandwidth import schedule
from collections import Counter
from math import log2,isfinite,isclose
from statistics import mean


def slope(rows):
    x=[r['F'] for r in rows]
    return sum((mean(x)-v)*log2(r['avg']) for r,v in zip(rows,x))/sum((v-mean(x))**2 for v in x)


def run():
    data=check('bridge')['bridge']
    assert data['frames']==84*64 and len(data['cases'])==12
    found={}
    for item in data['cases']:
        s,method,mode=(item[k] for k in ['s','method','mode'])
        rows=item['rows']
        assert s in range(1,4) and method in ['path','radius2'] and mode in ['project','full']
        assert 0<=item['direct']<1.e-12
        assert [r['F'] for r in rows]==list(range(54,127,9))
        d=9 if mode=='full' else s*(s+3)//2
        for r in rows:
            F=r['F']
            w=min(42,F//d)
            assert r['widths'][2]==w and r['peaks'][2]==d*w
            used=2*d*w
            for i,n in enumerate([7,6]):
                trees=schedule(n)[method]
                assert data['frames']%len(trees)==0
                counts=Counter(e for t in trees for e in t)
                scale=9*max(counts.values())/len(trees)
                b=r['widths'][i]
                assert b*scale<=F+1.e-9 and (b+1)*scale>F
                assert isclose(b*scale,r['peaks'][i])
                used+=round(2*9*b*sum(counts.values())/len(trees))
            assert r['bits']==used and max(r['peaks'])<=F
            assert all(isfinite(x) and x>0 for x in r['KL'])
            assert isclose(r['avg'],(7*r['KL'][0]+6*r['KL'][1])/13,rel_tol=1.e-12)
        found[s,method,mode]=rows
        theory=2/max(d,9 if method=='path' else 27/7)
        print(s,method,mode,'slope %.6f vs %.6f last5 %.6f KL@90 %.7g bits %d'%(
            slope(rows),theory,slope(rows[-5:]),rows[4]['avg'],rows[4]['bits']))
    assert len(found)==12
    for method in ['path','radius2']:
        assert found[3,method,'full']==found[3,method,'project']
    print('worst exact deviation',max(x['direct'] for x in data['cases']))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Enable assertions')
    run()
