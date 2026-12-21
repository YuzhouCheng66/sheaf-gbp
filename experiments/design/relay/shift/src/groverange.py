from grovepool import *
def check():
    D, M = 10000, 100000
    for n in range(625, 9900):
        lo, hi = 0, M
        z = n**2 * D**3 + n**3 * D**2 - n**5
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if mid**3 * D**5 <= M**3 * z:
                lo = mid
            else:
                hi = mid
        a, b = D - n - 1, D + n + 1
        r = 315 * b**9
        ell = sum(2 * (315 // j) * a**j * b**(9-j) for j in range(1, 10, 2))
        left = (3000 * (D**2 - n**2) * r * M**2)**3 * (D**3 - n**3)**2
        right = (1358 * D**4 * ell * (M**2 + M * lo + lo**2))**3
        assert left < right
    return n-624
def score(p,y,b,k,do_eval):
    A=p.pool[:,:k]*np.sqrt(y[:k])
    g=0.;cs=[]
    for H,T in zip(p.H,p.T):
        V=eig(A.T@H@A)[1][:,:b];c=V.T@A.T@T
        g+=np.sum(c**2);cs.append((V,c))
    return g,risk(p,p.pool[:,:k],y[:k],cs)[1].mean() if do_eval else None
def run(i):
    rows=[]
    if i==0:save('proof',[dict(cells=check())])
    for p in subjects(i):
        B=d=p.d;l=p.l.clip(min=0)
        for snr in (32,4,2,1):
            v=d/snr
            full,ub,yn,active=pooled(l,B,v,d)
            for b in (1,2,3,5):
                rho,u,y,m=pooled(l,B,v,b)
                denom=np.array([score(p,water(l[:k],B,v),b,k,False)[0]for k in range(1,active+1)])
                denom=np.maximum.accumulate(np.r_[denom,np.repeat(denom[-1],d-active)])
                assert min(ub-denom)>-1.e-7
                for name,q,r in [('cap',y,m),('full',yn,active)]:
                    f,e=map(np.array,zip(*(score(p,q,b,k,True)for k in range(1,r+1))))
                    f=np.r_[f,np.repeat(f[-1],d-r)];e=np.r_[e,np.repeat(e[-1],d-r)]
                    lo=min(f/ub);hi=min(rho,min(f/denom))
                    assert lo<=hi+2.e-7 and hi<=1.00001
                    if active<=b:assert abs(lo-rho)+abs(hi-rho)<1.e-6
                    if name=='cap':assert lo>=rho*u[-1]/ub[-1]-2.e-7
                    rows.append(dict(fold=i,src=p.name,B=B,snr=snr,b=b,active=active,exact=int(active<=b),method=name,low=lo,high=hi,ceiling=rho,physical=r,test=e.mean(),ratio=denom[-1]/ub[-1]))
        print(i,p.name,flush=True)
    save('range'+str(i),rows)
if __name__=='__main__':run(int(sys.argv[1]))
