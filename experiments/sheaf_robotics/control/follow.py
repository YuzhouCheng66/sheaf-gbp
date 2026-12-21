"""Post-diagnostic additional comparisons on a second holdout."""
from dataclasses import asdict,replace
import json,sys
import numpy as np
from control import Panel,Policy,rollout,ROOT
from validate_control import PANELS,frozen,COLUMNS
from diagnostics import dynamics
from tune import evaluate,score
BATCH=128
SEEDS=(61922491,61922513,61922521)
HERE=ROOT/'follow'
HERE.mkdir(exist_ok=True)
def calibrate():
    base=frozen()['couple4']
    # Same gains for quantized or exact moment, tree, and two-scalar alternatives.
    dense=[]
    for code in ('gaussian','tread','rise'):
        for scale in (.125,.25,.5,.75,1.,1.5,2.,3.):
            dense.append(evaluate(replace(base,mode='densewire',bits=2,
                                          coding=code,spread=scale)))
    return dense

def policies(panel,calibration):
    arms=frozen()
    base=arms['couple4']
    diag=arms['diag']
    response=dynamics(panel,diag)
    scale=max(1.,response['gain_norm'])
    norm=replace(diag,kp=diag.kp/scale,tau_scale=diag.tau_scale/np.sqrt(scale))
    return dict(single4=base,tree_same=replace(base,mode='tree',bits=32),
                single8_same=replace(base,bits=8),single32_same=replace(base,bits=32),
                dense2=Policy(**max(calibration,key=score)['spec']),
                dense2_gaussian=Policy(**max(
                    (r for r in calibration if r['spec']['coding']=='gaussian'),key=score)['spec']),
                shared_axis=replace(base,mode='shared_axis'),pca=replace(base,mode='pca'),
                diagonal=diag,normalized=norm,single8=arms['couple'],tree=arms['tree'],
                raw=arms['raw'],local_team=arms['local_team'])

def freeze():
    config=calibrate()
    data=dict(calibration=config,n=BATCH,seeds=SEEDS,columns=COLUMNS,
              panels={p.name:{k:asdict(s) for k,s in policies(p,config).items()} for p in PANELS})
    (HERE/'plan.json').write_text(json.dumps(data,indent=2)+'\n')

def run(k):
    plan=json.loads((HERE/'plan.json').read_text())
    for i,p in enumerate(PANELS):
        path=HERE/f'{p.name}_{k}.npz'
        if path.exists(): continue
        arms=policies(p,plan['calibration'])
        m={name:rollout(p,spec,SEEDS[k]+2027*i,BATCH) for name,spec in arms.items()}
        # Same episode identifiers and exogenous inputs as their four-substep runs.
        for name in ('single4','tree_same','single8'):
            m[name+'_sat16']=rollout(p,arms[name],SEEDS[k]+2027*i,BATCH,substeps=16)
        np.savez_compressed(path,**m)
        print(k,p.name,{key:int(y[:,2].sum()) for key,y in m.items()},flush=True)
if __name__=='__main__':
    if sys.argv[1]=='freeze': freeze()
    else: run(int(sys.argv[1]))
