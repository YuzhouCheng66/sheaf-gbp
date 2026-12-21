from groveflag import *
def pooled(l,B,v,r):
    # exact noiseless-outlet relaxation through width r. Assumes l is decreasing.
    q=np.sqrt(np.maximum(l[:r],0.))
    rates=(B/v+np.arange(1,r+1))/np.maximum(q.cumsum(),1.e-30)
    m=np.argmin(rates)+1
    U=np.maximum.accumulate(np.maximum(0.,np.cumsum(q*q)-q.cumsum()**2/(B/v+np.arange(1,r+1))))
    U[m:]=U[m-1]
    q=q[:m];cs=np.r_[0.,q.cumsum()];ls=np.r_[0.,np.cumsum(q*q)];G=np.r_[0.,U[:m]]
    def sol(a):
        # t_i level c_i^0.5 times inverse residual. Largest violated prefix gives next plateau.
        y=np.zeros(len(l));start=0
        while start<m:
            req=ls[start+1:,None]-ls[start]-a*(G[None,start+1:]-G[start])
            table=(cs[start+1:,None]-cs[start])/np.maximum(req,1.e-30)
            ts=np.minimum.accumulate(table,axis=0).diagonal()
            end=int(np.argmax(ts))+start+1
            t=ts[end-1-start]
            y[start:end]=np.maximum(0.,1.-1./(t*q[start:end]))
            start=end
        return y
    lo=0.;hi=1.
    for t in range(53):
        z=(lo+hi)/2;y=sol(z)
        if np.min(y)<-1e-7:raise ValueError(y)
        if np.sum(v*y/(1-y))<=B:lo=z
        else:hi=z
    y=sol(lo).clip(min=0)
    assert np.min(y[:-1]-y[1:])>=-1.e-7
    assert abs(np.sum(v*y/(1-y))-B)<2.e-5
    assert abs(min((y*l).cumsum()[:r]/U)-lo)<2.e-7
    # independent check: non-increasing marginal tail with drops only at tight prefixes
    t=1./(q*(1-y[:m]))**2
    # inactive suffix permits a common tail at the last positive multiplier
    npos=int((y[:m]>1e-10).sum())
    t[npos:]=t[npos-1]
    assert np.all(1/q[npos:]**2>=t[npos:]-1e-6)
    t=t/t[0]
    prob=-np.diff(np.r_[t,0.])
    assert prob.min()>=-1.e-7 and np.max(abs(prob*((y*l).cumsum()[:m]-lo*U[:m])))<2.e-7
    return lo,U,y,m
def run(i):
    rows=[];units=[];stress=[]
    for p in subjects(i):
        d=p.d;B=d;vs=[d/4,d/32,d,d/2]
        for v in vs:
            l=p.l.clip(min=0)
            full,ub,fy,active=pooled(l,B,v,d)
            for b in [1,2,3,5]:
                cap,u,y,m=pooled(l,B,v,b)
                low=cap*u[-1]/ub[-1]
                stress.append(dict(fold=i,src=p.name,b=b,v=v,B=B,active=active,priced=v==d/4,ceiling=cap,floor=low,gap=cap-low,ratio=u[-1]/ub[-1],full=full))
                if b!=3 or v!=d/4:continue
                for name,t in [('cap',3),('full',d)]:
                    times=[]
                    for z in range(9):
                        start=time.perf_counter()
                        ll,W=eig(sum(p.H));rho,U,y,m=pooled(ll.clip(min=0),B,v,t)
                        times.append(time.perf_counter()-start)
                    L=[p.units(p.base[p.s:])];gain=[]
                    for k in range(1,d+1):
                        f,g,c=witness(p,W[:,:k],y[:k])
                        loss=risk(p,W[:,:k],y[:k],c)[1]
                        L.append(loss);gain.append(f)
                        if k<=3 or name=='cap':
                            assert abs(f-np.dot(ll[:k],y[:k]))<2e-8
                    floor=min(gain/ub);assert floor<=cap+1.e-7
                    if name=='cap':assert min(gain/ub)>=low-1e-7
                    for law,h in [('uniform',np.r_[0.,np.ones(d)/d]),('trace',np.mean(list(traces(d).values()),axis=0))]:
                        loss=h@np.array(L)
                        rows.append(dict(fold=i,src=p.name,method=name,law=law,test=loss.mean(),seconds=np.median(times[1:]),active=m,exact=active<=3,ceiling=cap,floor=floor,low=low,pooled=full))
                        for j,a in enumerate(loss):units.append(dict(fold=i,src=p.name,method=name,law=law,unit=j,test=a))
        if i>=7:
            _,X,Y,n,s,u=next(raw(i))
            err=0.
            for q,t in zip(np.array_split(X,5,axis=1),Y):
                sd=t[:n].std(0);sd[sd<1.e-12]=1.
                err+=(((q[s:]-t[s:])/sd)**2).mean(axis=1)/5
            for j,a in enumerate(p.units(err)):units.append(dict(fold=i,src=p.name,method='persist_raw',law='direct',unit=j,test=a))
        print(i,p.name,cap,low,flush=True)
    save('simple'+str(i),rows);save('sunits'+str(i),units);save('stress'+str(i),stress)
if __name__=='__main__':run(int(sys.argv[1]))
