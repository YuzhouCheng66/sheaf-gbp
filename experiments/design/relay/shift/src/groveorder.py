from grovepool import *
from scipy.optimize import minimize
def score(p,W):
    return sum(eig(W.T@h@W)[0][0]for h in p.H)
def witness1(p,W):
    G=0*p.C
    for h in p.H:
        u=W@eig(W.T@h@W)[1][:,0];a=h@u
        if u@a>1.e-12:G+=np.outer(a,a)/(u@a)
    return G
def greedy(p,J):
    W=np.zeros((p.d,0))
    for k in range(5):
        P=np.eye(p.d)-W@W.T
        def first(H):
            a=P@eig(P@H@P)[1][:,0]
            if np.linalg.norm(a)<1.e-9:a=P[:,np.argmax(np.diag(P))]
            return np.column_stack([W,a/np.linalg.norm(a)])
        a=max([first(h)for h in [p.C,J,*p.H]],key=lambda x:score(p,x))
        for _ in range(15):
            t=first(witness1(p,a))
            if score(p,t)<=score(p,a)+1.e-10:break
            a=t
        W=a
    assert np.max(abs(W.T@W-np.eye(5)))<1.e-6
    return W
def upper(p,k):
    if k==1:return top(p.C,1)
    def fun(x):
        S=np.zeros_like(p.C);a=[]
        for z,(l,V)in zip(x,p.cache):
            S+=(V*(l-z).clip(min=0))@V.T;a.append(V[:,l>z])
        l,W=eig(S)
        return l[:k].sum()+x.sum(),np.array([1.-np.sum((W[:,:k].T@Q)**2)for Q in a])
    x0=np.array([l[1]for l,V in p.cache]).clip(min=0)
    z=minimize(fun,x0,jac=True,bounds=[(0,l[0])for l,V in p.cache],method='L-BFGS-B',options=dict(maxiter=65))
    return min(z.fun,fun(x0)[0],top(p.C,k),sum(l[0]for l,V in p.cache))
def single(p,meta,real=True):
    rows=[];units=[];design={};time_used={}
    t=time.perf_counter();design['pooled']=eig(sum(p.H))[1][:,:5]
    time_used['pooled']=time.perf_counter()-t
    t=time.perf_counter();L,J=p.matrices([1]*5);design['head']=eig(J)[1][:,:5]
    time_used['head']=time.perf_counter()-t
    t=time.perf_counter();design['greedy']=greedy(p,J)
    time_used['greedy']=time_used['head']+time.perf_counter()-t
    for k in range(1,6):
        hi=upper(p,k);plans={q:w[:,:k]for q,w in design.items()}
        t=time.perf_counter()
        starts=list(plans.values())+[eig(L)[1][:,:k]]
        f,(a,_,_),it=max([p.alternate(w,1,48)for w in starts],key=lambda z:z[0])
        plans['informed']=a
        time_used['informed']=time.perf_counter()-t
        assert f<=hi+2.e-7
        if not real and meta['rot']==0:
            value=max(sum(max(np.diag(h)[list(S)])for h in p.H)for S in itertools.combinations(range(p.d),k))
            assert abs(f-value)<1.e-7,(k,f,value)
            hi=value
        for q,W in plans.items():
            g=score(p,W)
            assert g<=f+1.e-7
            risk=''
            if real:
                fit,dv,err=p.evaluate(p.plan(W,1));risk=err.mean()
                assert abs(fit-g)<1.e-7
                if meta['priority']==0:
                    for j,e in enumerate(err):
                        units.append(dict(**meta,k=k,method=q,unit=j,test=e))
            rows.append(dict(**meta,k=k,method=q,gain=g,hi=hi,ref=f,lower=g/hi,upper=g/f,test=risk,seconds=time_used[q]))
    return rows,units
def synthetic():
    rows=[]
    for m in [3,5,9]:
        for c in [0,.02,.1,.25,.5,.8]:
            p=object.__new__(Study);d=p.d=5+m
            I=np.eye(d)
            p.T=[np.column_stack([np.sqrt(.9)*I[:,0],np.sqrt(1-c*c)*I[:,j]+c*I[:,0]])for j in (1,2)]
            p.T+=[I[:,3:3+m]*np.sqrt(1.2)]+[I[:,j:j+1]*np.sqrt(1.1)for j in (3+m,4+m)]
            p.H=[t@t.T for t in p.T];p.C=sum(p.H);p.cache=[eig(h)for h in p.H]
            out,_=single(p,dict(rot=c,m=m),False);rows.extend(out)
    save('conflict',rows)
def run(i):
    rows=[];units=[];trunc=[]
    bank=list(csv.DictReader(open(ROOT/('grove-front%d.csv'%i))))
    for p in subjects(i):
        ub=np.array([float(r['upper'])for r in bank if r['src']==p.name and r['noisy']=='1' and r['method']=='selected'])
        t=time.perf_counter();J=p.matrices([3]*5)[1];l,U=eig(J)
        B=p.d;v=B/4
        rho,den,y,m=pooled(l.clip(min=0),B,v,B)
        a=bywidth(p,U,y)
        elapsed=time.perf_counter()-t
        for k,(g,G,Cs) in enumerate(a,1):
            test=risk(p,U[:,:k],y[:k],Cs)[1].mean()
            assert g<=ub[k-1]+1.e-7
            trunc.append(dict(fold=i,src=p.name,k=k,gain=g,ratio=g/ub[k-1],test=test,seconds=elapsed))
        Y=p.Y;T=p.T
        for q in range(6):
            fac=np.ones(5)
            if q:fac[q-1]=4.
            fac=np.sqrt(fac/fac.mean())
            p.Y=[y*e for y,e in zip(Y,fac)];p.T=[t*e for t,e in zip(T,fac)]
            p.H=[t@t.T for t in p.T];p.C=sum(p.H);p.cache=[eig(h)for h in p.H]
            r,u=single(p,dict(fold=i,src=p.name,priority=q))
            rows.extend(r);units.extend(u)
        print(i,p.name,flush=True)
    save('order'+str(i),rows);save('ounits'+str(i),units);save('trunc'+str(i),trunc)
if __name__=='__main__':
    i=int(sys.argv[1])
    if i==4:synthetic()
    else:run([0,6,7,8][i])
