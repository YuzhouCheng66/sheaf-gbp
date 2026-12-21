from groveflag import *
def make_frame(x):
    M=np.diag(np.sqrt(x))
    for t in range(len(x)-1):
        a=np.sum(M[t:]*M[t:],axis=1);i=t+np.argmax(a);j=t+np.argmin(a)
        if a.max()-a.min()<1.e-11:break
        c=np.sqrt(np.clip((1-a.min())/(a.max()-a.min()),0,1));s=np.sqrt(1-c*c)
        u=c*M[i]+s*M[j];w=-s*M[i]+c*M[j]
        M[i]=u;M[j]=w;M[[t,i]]=M[[i,t]]
    return max(np.max(abs((M*M).sum(1)-1)),np.max(abs(M.T@M-np.diag(x))))
def run(i):
    stats=[];unit=[]
    curves=list(csv.DictReader(open(ROOT/('grove-front%d.csv'%i))))
    for p in subjects(i):
        d=p.d;B=d;v=d/4;X=p.Z;Y=p.Y
        def add(y,se):
            loss=sum(np.sum((a[p.n:]-b[p.n:])**2,axis=1)for a,b in zip(Y,y))
            return loss[:p.s-p.n].mean(),se,p.units(loss[p.s-p.n:])
        n=p.n;l,V=eig(X[:n].T@X[:n]/n)
        def ridge(a):
            R=V/np.maximum(l+a,1.e-7)@V.T
            return add([X@(R@(X[:n].T@y[:n]/n))for y in Y],a)
        dv,r,loss=min([ridge(x) for x in [0.,.0001,.001,.01,.03,.1,.3,1.,3.]],key=lambda x:x[0])
        def record(name,arr,param,law='direct',floor='',seconds='',err=''):
            stats.append(dict(fold=i,src=p.name,method=name,law=law,param=param,fitfloor=floor,test=arr.mean(),seconds=seconds,frame_error=err))
            for u,z in enumerate(arr):unit.append(dict(fold=i,src=p.name,law=law,method=name,unit=u,test=z))
        record('ridge',loss,r)
        if i>=7:
            _,_,err=add([x/np.sqrt(5*x.shape[1])for x in np.array_split(X,5,axis=1)],0)
            record('persist',err,'')
        u=[r for r in curves if r['src']==p.name and r['noisy']=='1'and r['method']=='selected']
        ub=np.array([float(r['upper'])for r in u]);assert len(ub)==d
        z=np.array([float(r['eta'])for r in u])
        test=make_frame(v*z/(1-z));assert test<2.e-6
        start=time.perf_counter()
        pooled=np.array([a[0]for a in bywidth(p,p.pool,np.ones(d))])
        score=[min(np.r_[pooled[:m],np.repeat(pooled[m-1],d-m)]*B/(B+m*v)/ub)for m in range(1,d+1)]
        j=int(np.argmax(score))+1
        base=time.perf_counter()-start
        top1=(score[j-1],j,0)
        for pw in (0.5,1.,1.5,2.,3.):
            for m in range(1,d+1):
                a=np.arange(1.,m+1)**(-pw);x=B*a/a.sum();y=x/(x+v)
                f=np.array([witness(p,p.pool[:,:k],y[:k])[0]for k in range(1,m+1)])
                t=min(np.r_[f,np.repeat(f[-1],d-m)]/ub)
                if t>top1[0]:top1=(t,m,pw)
        tm=time.perf_counter()-start
        for name,(floor,m,pw),times in [('cut4',(score[3],4,0),0.),('cut',(score[j-1],j,0),base),('power',top1,tm)]:
            a=np.arange(1.,m+1)**(-pw);x=B*a/a.sum();y=x/(x+v)
            err=make_frame(np.r_[x,np.zeros(d-m)])
            assert err<1.e-7
            L=[p.units(p.base[p.s:])]
            for k in range(1,m+1):
                W=p.pool[:,:k];f,G,cs=witness(p,W,y[:k])
                assert f>=floor*ub[k-1]-1.e-8
                L.append(risk(p,W,y[:k],cs)[1])
            L=np.array(L+[L[-1]]*(d-m))
            for law,h in [('uniform',np.r_[0.,np.ones(d)/d]),('trace',np.mean(list(traces(d).values()),axis=0))]:
                record(name,h@L,str(m)+' '+str(pw),law,floor,times,max(err,test))
        print(i,p.name,j,top1,test,flush=True)
    save('control'+str(i),stats);save('cunits'+str(i),unit)
if __name__=='__main__':run(int(sys.argv[1]))
