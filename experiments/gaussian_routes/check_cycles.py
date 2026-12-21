"""Check archived LP certificates, wire accounting and budget policies offline."""
from fractions import Fraction as F
from collections import Counter
from math import ceil,isclose
from statistics import mean
from itertools import combinations
from cut_audit import verify
from check_followups import check

def graphs():
    db=check('cuts')['cuts']
    assert len(db)==117
    for row in db:
        verify(row)
    counts=Counter((z['case'],F(z['lp'])<z['steiner']) for z in db)
    assert counts=={('random_connected',False):72,('grid',False):36,
                   ('missing_one',True):3,('universal_relay',False):3,('all_active',False):3}
    print('Rational primal/dual certificates',len(db),counts)

def packets():
    rows=check('moments')['moments']['runs']
    assert len(rows)==36
    assert {(z['m'],z['r'],z['bits']) for z in rows}=={
        (m,r,b) for m in (3,4,7) for r in (2,3,6) for b in (8,12,16,64)}
    peaks=0
    for row in rows:
        m,r,t,b=(row[k] for k in ('m','r','t','bits'))
        assert t==r*(r+1)//2 and row['frames']==64
        for key,total in [('tree',(3*m+2)*t),('coded',(3*m+1)*t+ceil(t/(m-1))),('dense',4*m*t)]:
            z=row[key]
            assert z['precision_scalars']==total and z['natural_scalars']==4*m*r
            assert z['packets']==len(z['packet_trace'])
            assert sum(a[3] for a in z['packet_trace'])==4*m*r
            assert sum(a[4] for a in z['packet_trace'])==total
            sums=Counter()
            for phase,i,j,h,q,size in z['packet_trace']:
                assert size==16+ceil((h+q)*b/8)
                i,j=sorted((i,j))
                assert (i==0 and 1<=j<=m) or (1<=i<=m and m<j<=2*m and j!=m+i)
                sums[i,j]+=8*size
            assert sum(sums.values())==z['wire_bits']
            assert max(sums.values())==z['max_bidirectional_edge_bits']
            if b==64:
                assert max(z['mean']['max_abs'],z['covariance']['max_abs'])<7e-16
        if b==64:
            assert row['tree']['max_bidirectional_edge_scalars']==2*(r+t)
            assert row['coded']['max_bidirectional_edge_bits']<row['tree']['max_bidirectional_edge_bits']
            peaks+=1
    print('Lower float64 peak',peaks,'net wire wins',sum(x['coded_vs_tree']['net_wire_saving_bits']>0 for x in rows))


def budget():
    checks=check('independent')['independent']
    assert len(checks)==2
    for z in checks:
        assert z['minimum_loading_singular']>.037 and z['items']==32
        assert len(z['runs'])==105
        for r in z['runs']:
            assert r['bytes']==(25584 if r['coded'] else 26304 if r['bits']==64 else 13248)
            assert r['max_abs']<(2.3e-15 if r['bits']==64 else 1.1e-7)
    batches=check('batch')
    assert len(batches)==2
    for v in batches.values():
        rates=v['indices']
        assert rates==[0,6,6,8,6,8,8,9,6,8,8,9,8,9,10,11]
        pairs=[]
        assert len(v['layouts'])==35
        assert set(tuple(u['roles'][:4]) for u in v['layouts'])==set(combinations(range(7),4))
        for x in v['layouts']:
            assert sorted(x['roles'])==list(range(7))
            assert abs(x['all_probes_mse']['tree32']-x['test'][15])<1.4e-10
            assert abs(x['all_probes_mse']['coded']-x['test'][15])<2.e-14
            assert max(x['max_error'][k] for k in ['coded','tree'])<2.e-14
            assert [y['B'] for y in x['blocks']]==[1,2,4,8,32,128]
            for block in x['blocks']:
                B=block['B']
                c=block['selected']
                assert len(c)==16 and min(c)>=0 and sum(c)==B
                assert block['wire']==792*B+240
                assert block['tree_wire']==192+(36*B+6*sum(i*j for i,j in zip(c,rates)))*8
                assert block['tree_wire']<=block['wire']
                loss=sum(u*w for u,w in zip(x['test'],c))/B
                assert isclose(loss,block['tree_mse'],abs_tol=1.e-12)
                assert block['test_oracle']<=loss+1.e-12
                if B<=2:
                    assert abs(loss-x['test'][15])<1.e-12
                if B==32:
                    pairs.append((x['test'][15],loss,block['test_oracle']))
                    assert x['test'][15]<loss
        print('SARCOS',v['fold'],'B=32 coded, tree, optimistic tree',*[round(mean(a),7) for a in zip(*pairs)])

if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Enable assertions')
    graphs()
    packets()
    budget()
