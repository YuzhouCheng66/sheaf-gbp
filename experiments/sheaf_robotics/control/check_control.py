"""Audit the archived outcomes and replay a subset without mutating them."""
import json,math
from pathlib import Path
import numpy as np
import prepare_vendor
prepare_vendor.main()
from control import ROOT,Panel,Policy,rollout
from diagnostics import audit,reference_check
from validate_control import metadata
from summarize import stats

def checked_scores(rows,expected):
    observed=stats(rows)
    for key,value in expected.items():
        if value is None:
            assert observed[key] is None
        else:
            assert math.isclose(observed[key],value,abs_tol=1.e-10,rel_tol=1.e-10)

def main():
    config=json.loads((ROOT/'frozen.json').read_text())
    assert config==metadata()
    extra=json.loads((ROOT/'follow'/'plan.json').read_text())
    for folder,batch in [(ROOT/'results',config['batch']),(ROOT/'follow',extra['n'])]:
        key=ROOT if folder.name=='results' else folder
        table=json.loads((key/'summary.json').read_text())['stats']
        aggregate={k:[] for k in table['pooled']}
        for p in config['panels']:
            panel=Panel(**p)
            tag=panel.name
            audit(panel,Policy(**config['policies']['couple']))
            rows={k:[] for k in aggregate}
            for shard in range(3):
                with np.load(folder/f'{tag}_{shard}.npz') as raw:
                    assert set(raw.files)==set(aggregate)
                    for name in raw.files:
                        v=raw[name]
                        assert v.shape==(batch,8) and np.isfinite(v).all()
                        assert np.all(v[:,1:3].sum(axis=1)<=1)
                        rows[name].append(v)
            for name,episodes in rows.items():
                d=np.vstack(episodes)
                checked_scores(d,table[tag][name])
                aggregate[name].append(d)
        for name,episodes in aggregate.items():
            checked_scores(np.vstack(episodes),table['pooled'][name])
    print("All archived episode summary rows and source rank checks agree.")
    assert reference_check()<1.e-6
    clean=Panel('clean',noise=0.,initial=0.,force_noise=0.,force_bias=0.,gain=0.)
    for name in ['couple','tree','open']:
        spec=Policy(**config['policies'][name])
        assert rollout(clean,spec,105,4)[:,2].all()
    # Spot-check full closed-loop records, including independently matched factors.
    for ix,kind in [(0,'couple'),(0,'matched'),(0,'tree'),(3,'raw'),(6,'couple')]:
        panel=Panel(**config['panels'][ix])
        spec=Policy(**config['policies'][kind])
        x=rollout(panel,spec,config['seeds'][0]+1019*ix,config['batch'])
        with np.load(ROOT/'results'/f'{panel.name}_0.npz') as z:
            assert np.array_equal(x[:,:3],z[kind][:,:3])
            assert np.allclose(x,z[kind],atol=1.e-5)
    for ix,kind in [(0,'single4'),(4,'normalized')]:
        panel=Panel(**config['panels'][ix])
        spec=Policy(**extra['panels'][panel.name][kind])
        x=rollout(panel,spec,extra['seeds'][1]+2027*ix,extra['n'])
        with np.load(ROOT/'follow'/f'{panel.name}_1.npz') as z:
            assert np.array_equal(x[:,:3],z[kind][:,:3])
    print("Clean fixture and seven closed-loop spot replays passed.")

if __name__=='__main__': main()
