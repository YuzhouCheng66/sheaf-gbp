from grovepool import *
def family():
    out=[];rng=np.random.default_rng(73281)
    for m in [1,2,3,5,9,17,33]:
        d=B=m+4
        for c in [0.,.04,.25,.6,.95]:
            A=np.linalg.cholesky((1-c)*np.eye(4)+c*np.ones((4,4)))
            V=np.zeros((d,4));V[m:]=A.T*np.sqrt(.85)
            W=np.linalg.qr(rng.normal(size=(d,d)))[0]
            H0=W@np.diag(np.r_[1.1,np.ones(m-1),np.zeros(4)])@W.T
            p=object.__new__(Study)
            p.T=[W[:,:m]*np.sqrt(np.r_[1.1,np.ones(m-1)])]+[W@V[:,i:i+1]for i in range(4)]
            p.H=[t@t.T for t in p.T];p.C=sum(p.H);p.cache=[eig(h)for h in p.H]
            l,U=eig(p.C);J=p.matrices([1]*5)[1];h,Q=eig(J)
            noncom=max(np.linalg.norm(x@y-y@x)for x in p.H for y in p.H)
            # active values of the optimal output witness on the pooled order
            a=np.diag(U.T@J@U).clip(min=0)
            responsive=np.where(a>1.e-8)[0];r=a[responsive]
            assert len(r)==5 and np.allclose(r,h[:5])
            for snr in [4,32,256,2048]:
                v=B/snr
                best,den,ye,nn=pooled(h[:5],B,v,5)
                den=np.r_[den,np.repeat(den[-1],d-5)]
                _,_,yp,_=pooled(l.clip(min=0),B,v,d)
                opt=np.r_[ye,np.zeros(d-5)]
                resp=np.zeros(d);resp[responsive]=ye
                for mode,basis,y in [('pooled',U,yp),('pruned',U,resp),('heads',Q,opt)]:
                    # For these orders, aligned first-client optimum uses the 1.1 mode.
                    # Evaluate independently by compressed eigenproblems at each k.
                    g=[]
                    for k in range(1,d+1):
                        Bk=basis[:,:k]*np.sqrt(y[:k])
                        g.append(sum(top(Bk.T@x@Bk,1)for x in p.H))
                    assert np.max(g-den)<1.e-7
                    if mode=='heads':assert abs(min(g/den)-best)<1.e-7
                    if m>=5 and c==.04 and mode!='heads':assert g[4]<=1.1+1.e-7
                    out.append(dict(m=m,d=d,c=c,snr=snr,method=mode,commutator=noncom,optimal=best,ratio=min(g/den),k5=g[4],M5=den[4],noiseless5=a[:5].sum(),avg=np.mean(g/den)))
    save('family',out)
def direction():
    out=[]
    for d in [2,4,8,16,32,64,128]:
        for seed in range(5):
            g=np.random.default_rng(55109+seed+100*d)
            n=16384;x=g.normal(size=(n,d));e=g.normal(size=(n,d))
            u=g.normal(size=d);u/=np.linalg.norm(u)
            y,r=protect(d,d,d)
            def gain(z,w,a):
                est=z*a+w*np.sqrt(a*(1-a))
                return (2*z*est-est*est).mean(axis=0)
            sim=gain(x,e,y).cumsum()
            ref=np.array([gain(x[:,:k],e[:,:k],1/(1+k)).sum()for k in range(1,d+1)])
            target=x@u;noise=e@u
            sg=gain(target,noise,1/(1+d));rg=gain(target,noise,.5)
            out.append(dict(d=d,seed=seed,n=n,width=r,sim=min(sim/ref),unknown=2/(d+1),scalar=sg/rg,gg=sg,rg=rg))
    save('direction',out)
def uniform(i):
    rows=[]
    front=list(csv.DictReader(open(ROOT/('grove-front%d.csv'%i))))
    for p in subjects(i):
        d=B=p.d;v=d/4
        y=water(p.l*np.arange(d,0,-1),B,v)
        a=bywidth(p,p.pool,y)
        for k,(g,G,c)in enumerate(a,1):
            q=[r for r in front if r['src']==p.name and int(r['k'])==k and r['noisy']=='1']
            upper=float(q[0]['upper'])
            assert g<=upper+1.e-7
            test=risk(p,p.pool[:,:k],y[:k],c)[1].mean()
            rows.append(dict(fold=i,src=p.name,k=k,uniform=test,ratio=g/upper,beats_ref=int(g>float(q[0]['ref'])+1.e-9),
                       **{r['method']:r['test']for r in q if r['method']in ('pooled_equal','pooled_sharp','selected','adaptive')}))
    save('uniform'+str(i),rows)
if __name__=='__main__':
    i=int(sys.argv[1])
    if i==0:family()
    elif i==1:direction()
    else:uniform([0,6,7,8][i-2])
