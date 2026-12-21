"""Boundary extension of the pilot grid, kept separate to retain first outcomes."""
import json,sys
from itertools import product
from dataclasses import replace
from tune import ROOT,MODES,Policy,candidates,evaluate,score
LABELS=MODES+['couple4','dense4']

def configs(label):
    mode={'couple4':'couple','dense4':'densewire'}.get(label,label)
    bits={'couple4':4,'dense4':2}.get(label,next(candidates(mode)).bits)
    if mode!=label:
        yield from (replace(x,bits=bits) for x in candidates(mode))
    for kp,ts,p,e in product([24.,40.,56.],[2.4,2.8,3.2],
                             [.0015,.004,.012],[.1,.5,1.5] if mode in ('raw','diag') else [1.]):
        yield Policy(mode,kp=kp,tau_scale=ts,prior=p,edge=e,bits=bits)

def load():
    folder=ROOT/'pilot'
    result={}
    for name in LABELS:
        rows=sum((json.loads((folder/f'ext_{name}_{k}.json').read_text()) for k in range(3)),[])
        assert len(rows)==len(list(configs(name)))
        if name in MODES:
            rows+=sum((json.loads((folder/f'{name}_{k}.json').read_text()) for k in range(3)),[])
        result[name]=max(rows,key=score)
        result[name]['count']=len(rows)
    return result

def main():
    k=int(sys.argv[1])
    for name in LABELS:
        path=ROOT/'pilot'/f'ext_{name}_{k}.json'
        if path.exists(): continue
        rows=[evaluate(s) for s in list(configs(name))[k::3]]
        path.write_text(json.dumps(rows,indent=1)+'\n')
        print(name,k,max(rows,key=score),flush=True)

if __name__=='__main__': main()
