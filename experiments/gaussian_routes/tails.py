"""Ablate clipping by replaying the continuous protocols at identical resolution."""
from pathlib import Path
import json
import numpy as np
import continuous as c

base_scales=c.scales
base_quant=c.quant
base_reduce=c.reduce
counts_grid=[]


def quant(a,s,b,counters):
    # Two regional reductions, two bridge operations, two returns per setting.
    j=len(counts_grid)%6
    name=('source','bridge','return')[j//2]
    dim={2:1,5:2,9:3}[a.shape[-1]]
    out=abs(a)>s
    counts_grid.append([name,int(out[...,:dim].sum()),int(out[...,dim:].sum())])
    if finite:return base_quant(a,s,b,counters)
    # This branch is a diagnostic. The integer index has no finite alphabet.
    counters['clip']+=int(out.sum())
    L=1<<b
    return ((2*np.floor((a/s+1)*(.5*L))+1-L)/L)*s


def reduce(x,n,rotate,b,s,counts):
    if finite:return base_reduce(x,n,rotate,b,s,counts)
    return x[:,0]+quant(x[:,1:],s,b-2,counts).sum(axis=1)


def replay(fold):
    counts_grid.clear()
    report=c.run(fold)
    it=iter(counts_grid)
    for case in report['cases']:
        for rec in case['records']:
            for row in rec['rows']:
                charges=[next(it) for _ in range(6)]
                assert sum(a+b for k,a,b in charges)==row['clip']
                row['outside']=charges
    assert next(it,None) is None
    return report


if __name__=='__main__':
    c.quant=quant
    c.reduce=reduce
    data={}
    for finite in (True,False):
        c.scales=(lambda a:4*base_scales(a)) if finite else base_scales
        data['wide' if finite else 'infinite']=[replay(i) for i in (0,1)]
    Path('tails.json').write_text(json.dumps(data,allow_nan=False,indent=2)+'\n')
