"""Estimate the interval at the exact fitted least favorable law, rather than substituting another prior."""
from grovecalibrate import *
from grovestats import samples
def run(i):
    data=list(csv.DictReader(open(ROOT/('grove-game%d.csv'%i))))
    sub=subjects(i)if i<9 else source(fresh())
    n=len(sub[0].counts);rng=np.random.default_rng(692100+i)
    ix=(((rng.integers(n,size=(10000,21,1))+np.arange(21))%n).reshape(-1,n)if i==9 else samples(5610+i,n,i))
    freq=np.array([np.bincount(t,minlength=n)/n for t in ix])
    pairs=[]
    for snr in [1,4,32]:
        a=[]
        for p in sub:
            r=next(r for r in data if r['src']==p.name and int(r['snr'])==snr)
            law=np.array(r['law'].split(),float)
            f,x=assess(p,law,snr,False,False);g,y=assess(p,law,snr,True,False)
            assert abs(g-f-float(r['upper']))<1.e-7
            a.append(x[0]-y[0])
        d=np.mean(a,axis=0)
        lo,hi=np.quantile(freq@d,[.025,.975])
        pairs.append(dict(fold=i,snr=snr,units=n,diff=d.mean(),lo=lo,hi=hi))
    save('leastpairs'+str(i),pairs)
if __name__=='__main__':run([0,6,7,8,9][int(sys.argv[1])])
