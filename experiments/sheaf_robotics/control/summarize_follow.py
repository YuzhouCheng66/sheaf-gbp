import json
import numpy as np
from summarize import ROOT,PANELS,stats,paired
folder=ROOT/'follow'

def main():
    panels={}
    for p in PANELS:
        values=[]
        for k in range(3):
            with np.load(folder/f'{p}_{k}.npz') as z:
                values.append(dict(z.items()))
        panels[p]={key:np.vstack([v[key] for v in values]) for key in values[0]}
    arms=list(panels[PANELS[0]])
    output={name:{k:stats(v) for k,v in values.items()} for name,values in panels.items()}
    output['pooled']={k:stats(np.vstack([panels[n][k] for n in PANELS])) for k in arms}
    contrasts=[]
    for a in ['single4','single8']:
        contrasts.extend([(a,b) for b in arms if b!=a])
    contrasts.extend([('normalized','diagonal'),('tree_same','tree_same_sat16')])
    effects={}
    for a,b in contrasts:
        diffs={k:v[a][:,2]-v[b][:,2] for k,v in panels.items()}
        effects[a+'__'+b]={k:paired([d]) for k,d in diffs.items()}
        effects[a+'__'+b]['pooled']=paired(list(diffs.values()))
    (folder/'summary.json').write_text(json.dumps(dict(stats=output,paired=effects),indent=2)+'\n')
    for name in arms:
        print(name,*[round(s[name]['success_rate']*100,1) for s in output.values()],
              output['pooled'][name]['successes'])
    for name in ('single4__tree_same','single4__dense2','single4__shared_axis','single4__pca','single4__single4_sat16','single8__normalized','tree_same__tree_same_sat16'):
        print(name,effects[name]['pooled'])
if __name__=='__main__': main()
