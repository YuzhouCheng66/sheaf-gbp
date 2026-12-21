from groveprior import *
def diagnostic(a,p,split):
    rows=[];n=p.n;s=p.s;B=d=p.d;v=d/4
    for name in ['width','identity','both','neither','constant']:
        for j,key in enumerate([t for t in a if t!=p.name]):
            y=p.Y[j]
            l,W=p.cache[j]if name in ('identity','both') else (p.l,p.pool)
            total=np.zeros(6)
            for k in range(1,d+1):
                w=(np.arange(d)<k)if name in ('width','both')else np.arange(d,0,-1)
                eta=water(l*w,B,v)[:k] if name!='constant'else np.zeros(k)
                A=W[:,:k]*np.sqrt(eta)
                R=A.T@p.T[j];Z=p.X@A
                loss=Z@R-y;noise=np.sum((1-eta)[:,None]*R**2)
                err=loss[s:];dev=loss[n:s];mu=err.mean(0)
                sq=lambda x:np.sum(x*x,axis=-1).mean()
                total+=np.array([sq(loss[:n])+noise,sq(dev)+noise,sq(err)+noise,sq(mu),sq(err-mu)+noise,sq(err-dev.mean(0))+noise])/d
            assert abs(total[2]-total[3]-total[4])<1.e-7
            rows.append(dict(split=split,src=p.name,tgt=key,method=name,fit=total[0],val=total[1],test=total[2],mean2=total[3],centered=total[4],valoffset=total[5]))
    return rows
def run():
    a=fresh();r=[];d=[]
    for key,V in a.items():
        t=V[:1323];s=V[1764:];b=V[1323:1764]
        sd=t.std(0);sd[sd<1.e-12]=1.
        d.append(dict(key=key,fitmean=t.mean(),valmean=b.mean(),testmean=s.mean(),medsd=np.median(sd),minsd=sd.min(),rms_shift=np.mean(((s.mean(0)-t.mean(0))/sd)**2)**.5,
                      variance_ratio=np.mean(s.var(0)/sd**2)))
    for sp,perm in [('time',None),('shuffle',np.random.default_rng(793008).permutation(2205))]:
        for p in source(a,perm):
            r.extend(diagnostic(a,p,sp))
            print(sp,p.name,flush=True)
    save('diag',r);save('moments',d)
if __name__=='__main__':run()
