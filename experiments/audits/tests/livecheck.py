"""Check the two timing records without rerunning inference or measuring old times."""
from pathlib import Path
from collections import Counter
import json, numpy as np
from cover import relative,layout,exact_list
from panel import Service
def read(pattern):
    data={}
    for p in Path('results/live').glob(pattern):
        for line in p.read_text().splitlines():
            x=json.loads(line)
            k=(x['i'],x['world'],x['policy'])
            assert k not in data
            data[k]=x
    assert len(data)==960
    return data
def main():
    cpu=read('cpu*');gpu=read('cuda*')
    print('Different raw clean codes in live trials',sum(cpu[i,'clean','direct']['x']!=gpu[i,'clean','direct']['x'] for i in range(48)))
    changed=Counter();status=Counter()
    for i,w,p in sorted(cpu):
        a,b=cpu[i,w,p],gpu[i,w,p]
        assert a['sets']==b['sets']
        if np.ptp(np.array(a['x'])-np.array(b['x']))>1.e-5:changed[w,p]+=1
        if (w,p)!=('spike','trim'):continue
        for machine,data in [('cpu',cpu),('gpu',gpu)]:
            clean=np.array(data[i,'clean','direct']['x'],int)
            worker=Service(clean,np.ones_like(clean),w,1,i);worker.target=i%25
            S=layout(25,1);Y=np.asarray(worker(S))
            C=exact_list(S,Y,1)
            assert len(C)==2 and any(np.ptp(x-clean)==0 for x in C)
            z=data[i,w,p]['x']
            assert any(np.ptp(x-z)<1.e-6 for x in C)
            status[machine,bool(np.ptp(clean-z)<1.e-6)]+=1
    print('Different solutions by policy',changed)
    print('Both trimmers returned members of the two-element list',status)
if __name__=='__main__':main()
