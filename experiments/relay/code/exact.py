"""Exact sampling law for batch.py including discrete ties."""
from batch import N,A,B,alpha,np,P,write,hypergeom,csv
from itertools import combinations,product
from fractions import Fraction
from math import comb
def audit_tail(n,a,b,k,sizes):
    # Each complete group is a prefix ending at a tied margin boundary.
    d=sum(sizes)
    if d<=b:return 0.
    if d<b+k:return float(hypergeom.cdf(d-b-1,n,d,a))
    blocks=np.cumsum([0]+list(sizes))
    vindex=np.searchsorted(blocks,b+k)
    u,v=blocks[vindex-1:vindex+1]
    p=hypergeom.cdf(u-b-1,n,u,a)
    for j in range(max(0,u-b),k):
        mass=hypergeom.pmf(j,n,u,a)
        if mass>0:p+=mass*hypergeom.cdf(k-1-j,n-u,v-u,a-j)
    return float(p)
def law(m,d,a,b,k):
    x=np.sort(m[d])
    r=len(x)-np.searchsorted(x,m,side='left')-d.astype(int)
    s=(1-a/len(m))*hypergeom.cdf(k-1,len(m)-1,r,a)
    sizes=np.unique(x,return_counts=True)[1][::-1]
    p=audit_tail(len(m),a,b,k,sizes)
    return s,p
def finite():
    # Invariance to reindexing allows enumerating all multiplicity compositions.
    tests=masks=0
    for n in range(2,9):
        for up in range(n+1):
            for low in range(n-up+1):
                d=np.arange(n)<up+low
                m=(np.arange(n)<up).astype(float)
                for a in range(1,n):
                    z=np.zeros((comb(n,a),n),bool)
                    for row,group in zip(z,combinations(range(n),a)):row[list(group)]=True
                    for k in range(1,min(a,3)+1):
                        t=np.sort(np.where(z&d,m,-np.inf),axis=1)[:,-k]
                        accepted=(~z)&(m>t[:,None])
                        changes=(accepted&d).sum(1)
                        for b in range(0,min(n-k,3)+1):
                            s,p=law(m,d,a,b,k)
                            assert abs(p-np.mean(changes>b))<1e-10
                            assert np.max(abs(s-accepted.mean(0)))<1e-10
                            assert p<=hypergeom.cdf(k-1,n,a,b+k)+1e-10
                            tests+=1;masks+=len(changes)
    print('PASS exhaustive small two-level populations',tests,masks)
def main():
    rows=[]
    zs=np.load(P/'target-audit.npz')
    e=np.load(P/'target-expert.npz')['hits']==2
    for r in csv.DictReader(open(P/'target-routing.csv')):
        name=r['policy']
        m,d,c=(zs[name+'_'+key] for key in ['m','dis','ok'])
        k=int(r['k'])
        s,p=law(m,d,A,B,k)
        assert p<=float(r['bound'])+1e-11
        rows.append(dict(policy=name,exact_skips=s.sum(),expected_changes=s@d,
                         expected_net=s@(c*1.-e),prob_over=p,draws=r['draws'],observed_over=int(r['over_budget'])/int(r['draws'])))
        print(name,rows[-1])
    write('target-exact.csv',rows)
if __name__=='__main__':main();finite()
