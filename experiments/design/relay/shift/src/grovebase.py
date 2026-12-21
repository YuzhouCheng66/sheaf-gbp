from grovecore import *
def run(i):
    results=[];units=[]
    for p in subjects(i):
        t=time.perf_counter()
        g,plan,it=p.opt();solve=time.perf_counter()-t
        L,J=p.matrices([3]*5);s=np.trace(J)
        lo=s-np.trace(J)+top(J,5)
        hi=min(s-np.trace(L)+top(L,5),sum(p.l[:5]))
        assert lo-1.e-8<=g<=hi+1.e-8
        a,b,c=p.starts()
        trials={'joint':plan,'pooled':p.plan(a),'individual':p.plan(b),'gap':p.plan(c),'nested':p.nested(),'fourth':p.fourth(),
                'shared3':p.fixed(3),'shared4':p.fixed(4),'broadcast':p.fixed(10),'direct':p.fixed(p.d),'separate2':p.sep(),'pca':p.plan(np.eye(p.d)[:,:5])}
        for name,pa in trials.items():
            fit,val,risk=p.evaluate(pa)
            k=pa[0].shape[1];bs=[e.shape[1]for e in pa[1]]
            cost=k+(bs[0]if name=='broadcast' else sum(bs))
            results.append(dict(fold=i,src=p.name,d=p.d,method=name,k=k,bs=' '.join(map(str,bs)),cost=cost,fit=p.sq-fit,val=val,test=risk.mean(),
               baseline=p.units(p.base[p.s:]).mean(),gain=fit,joint=g,lower=lo,upper=hi,full=s,gap=hi-g,ratio=g/hi,extra=g-top(p.C,3),iters=it,solve=solve))
            for j,v in enumerate(risk):units.append(dict(fold=i,src=p.name,unit=j,method=name,test=v))
        print(i,p.name,g,hi,flush=True)
    return results,units
if __name__=='__main__':
    i=int(sys.argv[1]);r,u=run(i)
    save('base'+str(i),r);save('units'+str(i),u)
