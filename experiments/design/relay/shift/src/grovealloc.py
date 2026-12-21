from grovecore import *
from scipy.optimize import minimize_scalar
def allocate(p,w,cap,minwidth=1):
    k=w.shape[1]
    a=[eig(w.T@h@w)for h in p.H]
    b=[minwidth]*5
    extra=sorted([(l[j],-j,-i)for i,(l,u)in enumerate(a)for j in range(minwidth,k)],reverse=True)
    for val,j,i in extra[:max(0,cap-sum(b))]:b[-i]+=1
    rs=[u[:,:j]for j,(l,u)in zip(b,a)]
    return (w,rs,[(w@r).T@t for r,t in zip(rs,p.T)])
def value(plan):return sum(np.sum(c*c)for c in plan[2])
def improve(p,w,cap,niter=50):
    prev=-np.inf;k=w.shape[1]
    for it in range(niter+1):
        plan=allocate(p,w,cap)
        score=value(plan)
        assert score>=prev-1.e-8
        if score-prev<1.e-10 or it==niter:return score,plan,it
        G=np.zeros_like(p.C)
        for t,c in zip(p.T,plan[2]):
            l,U=eig(c@c.T);v=l>1.e-12
            q=t@c.T@U[:,v]/np.sqrt(l[v])
            G+=q@q.T
        prev=score;w=eig(G)[1][:,:k]
def ub(p,k,cap):
    def fun(z):
        S=sum((V*(l-z).clip(min=0))@V.T for l,V in p.cache)
        return top(S,k)+cap*z
    r=minimize_scalar(fun,bounds=(0,max(l[0]for l,U in p.cache)),method='bounded',options={'xatol':1.e-10})
    return min(r.fun,fun(0.),sum(sorted([v for l,V in p.cache for v in l[:k]],reverse=True)[:cap]))
def starts(p,k):
    yield p.pool[:,:k]
    for b in [1,2,3,4]:
        a,c=p.matrices([b]*5)
        yield eig(c)[1][:,:k]
    # Fixed-k optimum includes the b=3 construction at k=5.
    if k==5:yield p.opt()[1][0]
    if k==4:yield p.fourth()[0]
def build(p,C=20):
    sweep=[];sel={};t=time.perf_counter()
    for k in range(1,min(C-5,p.d)+1):
        cap=C-k;w=p.pool[:,:k]
        pooled=allocate(p,w,cap)
        opt,plan,steps=max([improve(p,q,cap)for q in starts(p,k)],key=lambda r:r[0])
        hi=ub(p,k,cap)
        assert value(pooled)<=opt+1.e-7 and opt<=hi+1.e-7
        for name,pa in [('free',plan),('singlestep',pooled)]:
            gain,dv,risk=p.evaluate(pa)
            assert abs(gain-value(pa))<1.e-7,(k,gain,value(pa))
            lens=[r.shape[1] for r in pa[1]];cost=sum(lens)+k
            assert cost<=C
            row=dict(name=name,k=k,counts=' '.join(map(str,lens)),cost=cost,upper=hi,fitgain=gain,dev=dv,test=risk.mean(),steps=steps if name=='free'else 0)
            sweep.append(row)
            for metric,measure in [('train',gain),('val',-dv)]:
                q=name+'_'+metric
                if q not in sel or sel[q][0]<measure:sel[q]=(measure,pa,row)
    seconds=time.perf_counter()-t
    return sweep,sel,seconds
def run(i):
    sweeps=[];results=[];units=[]
    for p in subjects(i):
        s,w,tm=build(p);high=max(a['upper']for a in s)
        for r in s:sweeps.append(dict(fold=i,src=p.name,**r))
        for name,(_,plan,r) in w.items():
            g,dv,risk=p.evaluate(plan)
            results.append(dict(fold=i,src=p.name,rule=name,seconds=tm,UB=high,ratio=g/high,**r))
            for j,v in enumerate(risk):units.append(dict(fold=i,src=p.name,unit=j,method=name,test=v))
        print(p.name,w['free_train'][2]['fitgain'],high,flush=True)
    save('sweep'+str(i),sweeps);save('alloc'+str(i),results);save('aunits'+str(i),units)
if __name__=='__main__':run(int(sys.argv[1]))
