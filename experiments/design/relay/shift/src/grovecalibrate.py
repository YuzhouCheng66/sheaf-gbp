from groveprior import *
def assess(p,law,snr,ident,cal):
    B=p.d;v=B/snr;n=p.n;s=p.s;d=p.d;idx=np.arange(d)
    ll=law[::-1].cumsum()[::-1];risk=np.zeros((4,p.nt));fit=0.
    for j in range(5):
        l,Q=p.cache[j] if ident else (p.l,p.pool);Y=p.Y[j]
        for k in np.flatnonzero(law)+1:
            eta=water(l*(ll if ident else (idx<k)),B,v)[:k]
            A=Q[:,:k]*np.sqrt(eta)
            Z=p.X[n:]@A;R=A.T@p.T[j];fit+=law[k-1]*np.sum(R**2)
            w=1-eta
            tv=Z[:s-n];z=Z[s-n:];yv=Y[n:s];y=Y[s:]
            x0=tv.mean(0);y0=yv.mean(0)
            def err(C,b):
                return np.sum((z@C+b-y)**2,axis=1)+np.sum(w[:,None]*C*C)
            risk[0]+=law[k-1]*err(R,0.)
            if cal:
                dx=tv-x0;dy=yv-y0
                D=np.linalg.solve(dx.T@dx+len(dx)*np.diag(w),dx.T@dy)
                for ix,(G,b)in enumerate([(R,y0-x0@R),(D,0.),(D,y0-x0@D)],1):
                    risk[ix]+=law[k-1]*err(G,b)
    return fit,np.stack([p.units(a)for a in risk])
def run(i):
    sub=subjects(i)if i<9 else source(fresh())
    data=list(csv.DictReader(open(ROOT/('grove-game%d.csv'%i))))
    rows=[];extra=[]
    for p in sub:
        for r in data:
            if p.name!=r['src']:continue
            snr=int(r['snr']);law=np.array(r['law'].split(),float)
            f,x=assess(p,law,snr,False,False);g,y=assess(p,law,snr,True,False)
            assert abs(g-f-float(r['upper']))<1.e-7
            rows.append(dict(fold=i,src=p.name,snr=snr,prior=r['law'],fit=g-f,width=x[0].mean(),identity=y[0].mean(),diff=(x[0]-y[0]).mean()))
        if i==9:
            for ident in [False,True]:
                _,a=assess(p,np.ones(p.d)/p.d,4,ident,True)
                for j,name in enumerate(['original','intercept','slope','both']):
                    extra.append(dict(src=p.name,design='identity'if ident else 'width',change=name,risk=a[j].mean(),
                         norm_test=np.mean(p.X[p.s:]**2),norm_last=np.mean(p.X[p.s:,-1]**2),norm_first=np.mean(p.X[p.s:,0]**2)))
        print(i,p.name,flush=True)
    if i==9:save('calibration',extra)
    save('least'+str(i),rows)
if __name__=='__main__':run([0,6,7,8,9][int(sys.argv[1])])
