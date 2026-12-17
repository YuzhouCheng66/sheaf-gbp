"""Post hoc numerical control. Compare exact binary accumulation with ordinary float64."""
from route import write,P
from features import U,V,pairs
from exact import law
import numpy as np
import csv, time
def scaled(v):
    ints=[x.as_integer_ratio() for x in v]
    div=max(b for a,b in ints)
    return [a*(div//b) for a,b in ints],div
def calc(v):
    # 1-gap would lose the small terms if the row sums had already been rounded.
    vals,div=scaled(v)
    totals=[0]*10
    for a,(i,j) in zip(vals,pairs.tolist()):
        totals[i]+=a;totals[j]+=a
    rank=sorted(range(10),key=lambda i:-totals[i])
    return sorted(rank[:2]),(totals[rank[1]]-totals[rank[2]]-div)/div
def main():
    obs=[]
    for s in ['dev','test','confirm','target']:
        z=np.load(P/(s+'-full.npz'))['z']
        y=np.load(P/(s+'-labels.npz'))['gold']
        w=np.exp((z-z.max(1,keepdims=True))/.1)
        assert w.min()>0
        r=np.array([np.bincount(U,v,10)+np.bincount(V,v,10) for v in w])
        f=np.sort(np.argsort(-r,axis=1,kind='stable')[:,:2],axis=1)
        cold=np.sort(r,axis=1)
        gap=cold[:,-2]-cold[:,-3]
        start=time.perf_counter_ns()
        u,m=zip(*(calc(v) for v in w))
        cost=(time.perf_counter_ns()-start)/len(w)/1e3
        u=np.asarray(u); m=np.array(m)
        assert (u==f).all()
        row=dict(split=s,n=len(y),em=(u==y).all(1).sum(),ones=(gap==1).sum(),distinct=len(np.unique(gap)),
                 stable_distinct=len(np.unique(m)),extra_us=cost)
        if s=='target':
            d=np.load(P/'target-audit.npz')['cold_dis']
            e=np.load(P/'target-expert.npz')['hits']==2
            mask=np.random.default_rng(576003).choice(len(y),910,replace=False)
            audited=np.zeros(len(y),bool);audited[mask]=True
            q=np.sort(m[audited&d])[-3]
            local=(m>q)&~audited
            p,h=law(m,d,910,13,3)
            print('mask',local.sum(),(d&local).sum(),np.where(local,(u==y).all(1),e).sum(),'expected',p.sum(),p@d,h)
            np.savez_compressed(P/'target-stable.npz',m=m,local=local,prob=p,over=h)
        print(row)
        obs.append(row)
    write('saturation.csv',obs)
if __name__=='__main__':main()
