"""Frozen paired control tests. All three shards see the same fixed pilots."""
from pathlib import Path
from dataclasses import asdict,replace
import json,sys,time
import numpy as np
from control import Panel,Policy,rollout,build,setup,ROOT
from extend import load

BATCH=192
SEEDS=[77490371,77490523,77490649]
HARD=Panel('gust',noise=.0016,ratio=4.,force_noise=.04,force_bias=.015,gain=.04,pulse=.20)
PANELS=[
  Panel('main'),HARD,
  Panel('handles8',n=8),Panel('handles10',n=10),Panel('handles16',n=16),
  replace(HARD,name='radius60',radius=.60),
  Panel('shared',noise=.0016,ratio=4.,corr=.55,shared=.65,rotation=.61),
  Panel('wide',gap=.736,noise=.0028,ratio=5.,force_noise=.090,force_bias=.020,
        gain=.070,pulse=1.1,rotation=1.1)
]
COLUMNS=['ticks','contact','success','force_energy','saturation','pose_sse','wire_bits','packets']

def frozen():
    pilot=load()
    tuned={k:Policy(**v['spec']) for k,v in pilot.items()}
    base=tuned['couple']
    return {**tuned,
            'open':Policy('open'),
            'matched':replace(base,mode='factor'),
            'float':replace(base,bits=32),
            'near':replace(base,mode='near'),
            'missing':replace(base,mode='missing'),
            'yawblind':replace(base,mode='yawblind'),
            'naive':replace(base,mode='uncalibrated'),
            'sensor':replace(tuned['directed'],mode='sensor'),
            'axis':replace(tuned['directed'],mode='common'),
            'full4':replace(tuned['full'],bits=4),
            'dense4rise':replace(tuned['dense4'],coding='rise'),
            'couple4rise':replace(tuned['couple4'],coding='rise')}

def metadata():
    return dict(batch=BATCH,seed_rule='seeds[shard] + 1019 * panel_index',seeds=SEEDS,
                panels=[asdict(x) for x in PANELS],columns=COLUMNS,
                policies={k:asdict(v) for k,v in frozen().items()},
                tuning=load())

def run(shard):
    folder=ROOT/'results'
    folder.mkdir(exist_ok=True)
    config=metadata()
    assert config==json.loads((ROOT/'frozen.json').read_text())
    arms=frozen()
    for idx,panel in enumerate(PANELS):
        path=folder/f'{panel.name}_{shard}.npz'
        if path.exists(): continue
        data={}
        start=time.perf_counter()
        for kind,spec in arms.items():
            data[kind]=rollout(panel,spec,SEEDS[shard]+1019*idx,BATCH)
            assert np.all(data[kind][:,1:3].sum(axis=1)<=1)
        assert np.array_equal(data['couple'][:,:3],data['matched'][:,:3])
        print(shard,panel.name,round(time.perf_counter()-start,1),
              {k:int(v[:,2].sum()) for k,v in data.items()},flush=True)
        np.savez_compressed(path,**data)

if __name__=='__main__':
    if sys.argv[1]=='freeze':
        (ROOT/'frozen.json').write_text(json.dumps(metadata(),indent=2)+'\n')
    else:
        run(int(sys.argv[1]))
