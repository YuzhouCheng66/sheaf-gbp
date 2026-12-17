"""Consequences of one packet beyond the specified budget. Follow-up."""
from panel import load,DATA,MODELS,chosen,order
from cover import layout,decode,relative
from report import writer
import numpy as np
from collections import Counter
def run():
    out=[]
    for ds in DATA:
        for model in MODELS:
            x=load(ds,model)['code'];n,k=x.shape
            for t in ([1,2] if k==25 else [1]):
                S=layout(k,t)
                for kind in ['incident','random','late']:
                    tally=Counter()
                    for i,a in enumerate(x):
                        u=int(order(a)[-1]);b=a.copy();b[u]=int(a.max())+1024
                        rng=np.random.default_rng(91811+i+10000*t)
                        hits=0;ncalls=0
                        def query(Q):
                            nonlocal hits,ncalls
                            y=a[Q].copy()
                            if ncalls==0:
                                assert np.array_equal(S,Q)
                                if kind=='random':
                                    at=rng.choice(len(Q),t+1,replace=False)
                                    y[at]+=rng.integers(-1024,1025,(t+1,S.shape[1]));hits+=t+1
                                else:
                                    chosen_rows=np.flatnonzero((Q==u).any(1))[:t+int(kind=='incident')]
                                    y[chosen_rows]=b[Q[chosen_rows]];hits+=len(chosen_rows)
                            else:
                                assert kind=='late' or kind=='random'
                                if kind=='late':
                                    y[0]=b[Q[0]];hits+=1
                            ncalls+=len(Q)
                            return relative(y)
                        try:z=decode('audit',k,t,query)
                        except ArithmeticError:z=None
                        assert hits==t+1
                        if z is None:tally['reject']+=1
                        else:
                            tally['wrong' if np.ptp(z-a)>0 else 'correct']+=1
                            tally['wrong_top']+=int(chosen(order(z),k)!=chosen(order(a),k))
                        tally['calls']+=ncalls
                    if kind!='random':assert tally['wrong_top']==n
                    out.append(dict(panel=ds,model=model,t=t,kind=kind,n=n,**{j:tally[j] for j in ['correct','reject','wrong','wrong_top','calls']}))
    writer('results/overload.csv',out)
    for k in ['incident','random','late']:
        print(k,{j:sum(r[j] for r in out if r['kind']==k) for j in ['n','correct','reject','wrong','wrong_top','calls']})
if __name__=='__main__':run()
