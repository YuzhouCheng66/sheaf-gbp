"""Warm end-to-end inference per request. Run once per shard; every call recomputed."""
import json,time,os,sys,random
from pathlib import Path as P
import numpy as np
from cover import decode
from panel import Service,order,chosen
import score

class Live(Service):
    def __init__(self,entry,net,world,t,item,absolute):
        super().__init__(np.zeros(len(entry[1]),int),np.zeros(len(entry[1]),int),world,t,item,absolute)
        self.entry=entry;self.net=net;self.target=item%len(self.x)
        self.seen=[];self.time=0
    def __call__(self,S):
        self.waves+=1
        q,documents=self.entry
        self.rounds.append([list(map(int,s)) for s in S])
        # All requests from the same wave may be packed together.
        # Batching preserves repeated rows. There is no cache.
        tic=time.perf_counter_ns()
        pairs=np.concatenate(S)
        z=self.net.encode((q,[documents[i] for i in pairs]))
        self.lens[pairs]=z['attention_mask'].sum(1).numpy()
        scores=np.rint(self.net(z)*128).astype('int64')
        self.seen.extend(zip(pairs,scores))
        self.time+=time.perf_counter_ns()-tic
        Y=np.split(scores,np.cumsum(list(map(len,S)))[:-1])
        return self.report(S,Y)

def main():
    import torch
    shard,parts,n=map(int,sys.argv[1:])
    score.fix()
    model=os.getenv('RERANKER','mini')
    net=score.Scorer(model)
    ds=os.getenv('PANEL','scifact')
    data=json.loads(P('private/'+ds+'.json').read_text())[:n]
    policies=['direct','gbp','trim','anchor','absolute','audit','matched','static','top','huber']
    prefix=f'{score.DEVICE}-{model}-{ds}'
    path=P('results/live');path.mkdir(parents=True,exist_ok=True)
    warm=Live(data[0],net,'spike',1,0,False)
    for name in ('direct','audit','trim','matched','static','huber'):
        try:decode(name,25,1,Live(data[-1],net,'spike',1,1,name=='direct'))
        except (ArithmeticError,AssertionError,StopIteration,IndexError):pass
    with (path/(prefix+'-%02d.jsonl'%shard)).open('w') as f:
        for i in range(shard,n,parts):
            rng=random.Random(3414+i)
            settings=[(w,p) for w in ('clean','spike') for p in policies];rng.shuffle(settings)
            for world,policy in settings:
                p=Live(data[i],net,world,1,i,policy in ('absolute','direct'))
                tic=time.perf_counter_ns()
                try:x=decode(policy,25,1,p)
                except (ArithmeticError,AssertionError,StopIteration,IndexError):x=None
                elap=time.perf_counter_ns()-tic
                f.write(json.dumps(dict(i=i,policy=policy,world=world,ns=elap,work=p.time,tokens=p.tokens,words=p.words,slots=p.slots,waves=p.waves,calls=p.calls,x=None if x is None else x.tolist(),clean=[[int(a),int(b)] for a,b in p.seen],sets=p.rounds))+'\n')
            f.flush()
            print(prefix,i,flush=True)
if __name__=='__main__': main()
