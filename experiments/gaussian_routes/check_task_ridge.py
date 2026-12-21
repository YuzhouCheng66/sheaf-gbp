"""Independent checks of price, selection, and links to archived GBP grids."""
from collections import Counter
from itertools import product
from math import isclose,isfinite
from functools import lru_cache
from check_followups import check
from check_field_bridge import B,REGIONS,CAPS,WIDTHS,cuts,size,raw_symbols


@lru_cache(None)
def price(rot,b,w,u):
    d=Counter()
    for region in REGIONS:
        frames=B//len(region) if rot else B
        for v,p,k in cuts(region,rot):
            d[v,p]+=size(raw_symbols(b)**k,frames)
            d[p,v]+=size(1<<(k*u),frames)
        g=region[0]
        d[g,3-g]=size(1<<(w*(7-len(region))),B)
    return max(d.values())/B,sum(d.values())/B


def run():
    field=check('field')['field_bridge']['results']
    tasks=check('task')['task_ridge']
    assert len(tasks)==len(field)==2
    for doc,item in zip(field,tasks):
        assert doc['fold']==item['fold']
        t=item['task']
        assert isclose(t['central'],doc['ridge']['central_mse'],abs_tol=1.e-10)
        assert [tuple(r[:3]) for r in t['grid']]==list(product(WIDTHS,repeat=3))
        assert all(isfinite(r[3]) and r[3]>=0 for r in t['grid'])
        assert len(t['rows'])==2*len(CAPS)
        for ((rot,(axis,limit)),row) in zip(product([False,True],CAPS),t['rows']):
            assert (rot,axis,limit)==(row['packed'],row['axis'],row['limit'])
            prices=[price(rot,*r[:3]) for r in t['grid']]
            i=min((j for j,p in enumerate(prices) if p[int(axis=='total')]<=limit),
                  key=lambda j:(t['grid'][j][3],prices[j][1],prices[j][0],j))
            assert row['index']==i and list(prices[i])==row['price']
            assert isfinite(row['test']) and row['test']>=0
            if limit==24:print(item['fold'],'prediction only',rot,prices[i],row['test'])
        h=item['head']
        assert h['rank']==doc['selected_coupled_rank']
        assert len(h['ridge'])==7 and set(h['ridge'])<={1.e-6,1.e-4,.01,.1,1.}
        assert isfinite(h['exact']) and h['exact']>=0
        s=doc['cases'][h['rank']]['selected']
        assert [r['idx'] for r in h['rows']]==[i for i,r in enumerate(s) if r['objective']=='kl']
        for r in h['rows']:
            row=s[r['idx']]
            assert 0<=r['test'] and isfinite(r['test'])
            if row['limit']==24:
                print(item['fold'],'head',row['packed'],row['project'],r['test'])


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Enable assertions')
    run()
