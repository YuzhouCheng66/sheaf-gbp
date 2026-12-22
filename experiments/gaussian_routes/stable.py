"""Stable risk coefficients and width extension. See POWER_AUDIT.md."""
from itertools import product
from pathlib import Path
import json
import numpy as np
import power


def evaluate(data,y,noise):
    h0,h,rh,j0,j,rj = data
    H = np.repeat(h0+h.sum(axis=1),2)
    J = np.repeat(j0+j.sum(axis=1),2)
    y = np.repeat(y,2)
    M = H/J
    P = J/(1.+noise*J)
    ref = [float(power.score(y,M,P).mean()),float(((y-M)**2).mean())]
    ht,jt = h.ravel(),j.ravel()
    hoff,joff = (H-ht)[:,None],(J-jt)[:,None]
    records={}
    for mode in ('near','exact','exact_guard','finite','finite_guard','two','two_guard','smaller'):
        rows=[]
        for b in range(5,25 if mode in ('finite_guard','two_guard') else 17):
            coins = dict(near=0,exact=None,finite=b,two=2,smaller=b)[mode.split('_')[0]]
            vals,hp,dh = power.finite(ht,rh,b,coins)
            prcs,jp,dj = power.finite(jt,rj,b,coins)
            ix,iy = zip(*product((0,1),repeat=2))
            prob = hp[:,ix]*jp[:,iy]
            guard = (dj/(1<<coins) if coins is not None else 0.)+dh**2
            if mode=='smaller':
                guard = (dj+dh*np.sqrt(j0/(1.+noise*j0)))/(1<<b)
            elif not mode.endswith('_guard'):
                guard = 0.
            hq,jq = hoff+vals[:,ix],joff+prcs[:,iy]
            row = power.stats(H,J,y,hq,jq,prob,noise,guard,j0,b)
            g = row['guard']
            # Fractional positions on the same input grids. Evaluate each
            # two-point drift without subtracting nearly equal precisions.
            def frac(x,d):
                u = np.clip(x/d,0,(1<<b)-1)
                return u-np.floor(u)
            fh,fj = frac(ht,dh), frac(jt,dj)
            eh = dh*(hp[:,1]-fh)
            ej = dj*(jp[:,1]-fj)
            dj_errors = (np.array([[0.,1.]])-fj[:,None])*dj
            v = 1.+noise*J
            curv = (jp*dj_errors**2/(v[:,None]+noise*dj_errors)).sum(axis=1)
            gap0 = (noise*curv-ej)/v**2
            gap = gap0+g
            lin = -(M+noise*H)*gap0-M*g-eh*(1./v+noise*gap0)
            predicted = jq/(1.+noise*jq)-g
            rawgap = P-(prob*predicted).sum(axis=1)
            rawlin = (prob*(predicted*M[:,None]-hq/(1.+noise*jq))).sum(axis=1)
            err = max(float(abs(rawgap-gap).max()),float(abs(rawlin-lin).max()))
            assert err < 1.e-10
            bad = (gap<0)|((gap==0)&(lin!=0))
            worst = row['kl']+(.5*gap/P+.5*lin**2/np.where(gap>0,gap,1.)).mean()
            row.update(direct_bad=row['bad'],bad=int(bad.sum()),coefficient_error=err,
                       worst=None if bad.any() else float(worst))
            if not bad.any():
                assert worst+1.e-10>=max(row['measured'],row['kl'])
            if mode in ('exact','smaller') or mode.endswith('_guard'):
                assert not bad.any()
            rows.append(row)
        records[mode]=rows
    records['one_shared']=[]
    for a in range(4,17,2):
        probs = np.full((len(ht),2),.5)
        row = power.stats(H,J,y,hoff+power.split(ht,rh,a),joff+power.split(jt,rj,a),
                          probs,noise,(rj+rh**2)*2.**(-2*a),j0,3*a//2)
        assert not row['bad']
        row['a']=a
        records['one_shared'].append(row)
    return ref,records


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Enable assertions')
    x=power.dataset()
    power.evaluate=evaluate
    Path('stable.json').write_text(json.dumps([power.run(x,k) for k in range(2)],
                                               indent=2,allow_nan=False)+'\n')
