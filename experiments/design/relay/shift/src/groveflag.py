from grovecore import *
from scipy.optimize import minimize
def witness(p,W,eta):
    # columns w_i, shrinkage eta_i from raw input to whitened measurement estimates
    A=W*np.sqrt(eta)
    G=np.zeros_like(p.C);Cs=[]
    for H,T in zip(p.H,p.T):
        l,V=eig(A.T@H@A)
        V=V[:,:3]
        c=V.T@A.T@T
        ok=l[:3]>1.e-13
        z=T@c[ok].T/np.sqrt(l[:3][ok])
        G+=z@z.T
        Cs.append((V,c))
    return sum(np.sum(c*c)for V,c in Cs),G,Cs
def risk(p,W,y,cs):
    # conditional mean coeff y; standardized noise variance in each received channel = 1-y
    D=p.X[p.n:]@(W*np.sqrt(y))
    L=sum(((D@V@c-a[p.n:])**2).sum(1)+np.sum((1-y)[:,None]*(V@c)**2)
          for a,(V,c)in zip(p.Y,cs))
    return L[:p.s-p.n].mean(),p.units(L[p.s-p.n:])
def price(p,k):
    if k<=3:return top(p.C,k)
    b=3
    hi=np.array([l[0]for l,V in p.cache])
    start=np.array([l[b] for l,V in p.cache])
    def fun(x):
        S=np.zeros_like(p.C);a=[]
        for z,(l,V)in zip(x,p.cache):
            S+=(V*(l-z).clip(min=0))@V.T
            a.append(V[:,l>z])
        l,W=eig(S)
        return l[:k].sum()+b*x.sum(),np.array([b-np.sum((W[:,:k].T@Q)**2)for Q in a])
    res=minimize(fun,start,jac=True,bounds=[(0.,t)for t in hi],method='L-BFGS-B',options=dict(maxiter=45,ftol=1.e-11))
    return min(res.fun,fun(start)[0],fun(np.zeros_like(start))[0])
def majorant(U):
    # pool adjacent violators on increments
    a=[]
    for v in np.diff(np.r_[0,U]):
        a.append((v,1))
        while len(a)>1 and a[-2][0]/a[-2][1]<a[-1][0]/a[-1][1]:
            x,s=a.pop();y,t=a.pop();a.append((x+y,s+t))
    t=np.array([v/n for v,n in a for _ in range(n)]).clip(min=0)
    assert (t.cumsum()>=U-1e-9).all()
    return t
def water(l,B,v):
    z=np.sqrt(np.maximum(l,0));n=len(z)
    c=(B+v*np.arange(1,n+1))/np.maximum(1e-30,np.sort(z)[::-1].cumsum())
    x=(z*c.min()-v).clip(min=0)
    assert abs(x.sum()-B)<1.e-5
    return x/(x+v)
def protect(d,B,v):
    a=0.;b=1.;k=np.arange(d+1)
    f=np.diff(k*B/(B+k*v))
    for _ in range(62):
        t=(a+b)*.5
        if np.sum(v*t*f/(1-t*f))<=B:a=t
        else:b=t
    return a*f,a
def informed(p,k,W,B,v):
    g=-1.
    y=np.ones(k) if v==0 else water(np.diag(W.T@p.C@W),B,v)
    for it in range(41):
        t,G,Cs=witness(p,W,y)
        assert t>=g-1.e-8
        if t<g+2.e-11 or it==40:return t,W,y,G,Cs
        g=t;l,U=eig(G)
        W=U[:,:k]
        y=water(l[:k],B,v) if v else np.ones(k)
def complete(blocks,d):
    a=[]
    for block in blocks:
        for v in block.T:
            if a:
                Q=np.column_stack(a)
                for _ in range(2):v=v-Q@(Q.T@v)
            if np.linalg.norm(v)>1.e-8:a.append(v/np.linalg.norm(v))
            if len(a)==d:
                W=np.column_stack(a)
                assert abs(W.T@W-np.eye(d)).max()<1.e-7
                return W
    raise ValueError
def cert_dp(Gs,U):
    # Maximize a conservative floor from the last completed block or the current one.
    d=len(U);Es=[eig(G)for G in Gs]
    value=[l[:i+1].cumsum() for i,(l,X) in enumerate(Es)]
    states={(0,-1):(1.,())};best=(0.,())
    for m in range(d):
        for (u,last),(score,path) in list(states.items()):
            if m!=u:continue
            prev=0. if last<0 else value[last][-1]
            for i in range(last+1,d):
                n=min(d-m,i+1)
                v=min(score,np.min(np.maximum(prev,value[i][:n])/U[m:m+n]))
                key=(m+n,i)
                if key not in states or states[key][0]<v:
                    states[key]=(v,path+(i,))
                    if m+n==d and v>best[0]:best=states[key]
    return complete([Es[i][1][:,:i+1]for i in best[1]]+[np.eye(d)],d),best
def bywidth(p,W,y):
    return [witness(p,W[:,:k],y[:k])for k in range(1,p.d+1)]
def refine(p,W,y0,UB,B,v):
    y=y0.copy();a=bywidth(p,W,y)
    for it in range(4):
        M=np.tril(np.array([np.sum(W*(G@W),axis=0) for f,G,cs in a]))/UB[:,None]
        old=min(f/u for (f,g,c),u in zip(a,UB))
        def fun(z):return -z[-1]
        def con(z):return np.r_[M@(z[:-1]/(z[:-1]+v))-z[-1],B-z[:-1].sum()]
        def jac(z):return np.vstack([np.column_stack([M*(v/(z[:-1]+v)**2),-np.ones(len(M))]),np.r_[-np.ones(len(M)),0.]])
        x0=y*v/(1-y)
        res=minimize(fun,np.r_[x0,old],jac=lambda z:np.r_[np.zeros(len(y)),-1.],bounds=[(0,B)]*len(y)+[(0,1.001)],
             constraints=[dict(type='ineq',fun=con,jac=jac)],method='SLSQP',options=dict(ftol=1e-11,maxiter=120))
        x=res.x[:-1].clip(min=0)
        if not np.isfinite(x).all() or not x.sum():break
        x*=B/x.sum();yy=x/(x+v)
        r=bywidth(p,W,yy);score=min(f/u for (f,g,c),u in zip(r,UB))
        if score<old:break
        y,a=yy,r
        if score-old<2.e-7:break
    return y,a
def traces(d):
    T={}
    for r in csv.DictReader(open(ROOT/'loom2-trace.csv')):
        if r['ms']=='20' and r['test']=='1':
            hist=T.setdefault(r['trace'],np.zeros(d+1))
            hist[min(d,int(r['k']))]+=int(r['n'])
    assert len(T)==8
    return {k:x/x.sum()for k,x in T.items()}
def run(i):
    rows=[];tracks=[];units=[];profiles=[]
    for p in subjects(i):
        d=p.d;B=d;v=d/4.;y0,alpha=protect(d,B,v)
        law=traces(d);law['trace']=np.mean(list(law.values()),axis=0)
        law['uniform']=np.r_[0.,np.ones(d)/d]
        t=time.perf_counter()
        L,J=p.matrices([3]*5);po=p.pool;jo=eig(J)[1]
        U=np.array([price(p,k) for k in range(1,d+1)])
        costs=time.perf_counter()-t
        mu=majorant(U)
        topnoise=np.array([water(mu[:k],B,v)@mu[:k]for k in range(1,d+1)])
        t=time.perf_counter()
        def best(k,v,starters):
            return max((informed(p,k,W[:,:k],B,v) for W in starters),key=lambda a:a[0])
        exact=[best(k,0.,[po,jo,eig(L)[1]]) for k in range(1,d+1)]
        Gs=[r[3]for r in exact]
        dp,(lower,path)=cert_dp(Gs,U)
        anchors=[(min(l.clip(min=0).cumsum()/U),j,W)for j,G in enumerate(Gs+[J])for l,W in [eig(G)]]
        r,j,anchor=max(anchors,key=lambda a:a[0])
        candidates={'pooled':po,'head':jo,'anchor':anchor,'dp':dp,'axis':np.eye(d)}
        ordinary={q:bywidth(p,W,np.ones(d))for q,W in candidates.items()}
        assert min(a[0]/u for a,u in zip(ordinary['dp'],U))>=lower-1.e-6
        assert min(a[0]/u for a,u in zip(ordinary['anchor'],U))>=r-1.e-6
        selected=max(candidates,key=lambda q:min(a[0]/u for a,u in zip(ordinary[q],U)))
        design=time.perf_counter()-t
        for noise,UB in [(0.,U),(v,topnoise)]:
            t=time.perf_counter()
            if noise==0:
                designs={q:(candidates[q],np.ones(d),a)for q,a in ordinary.items()}
                chosen=selected;refit=exact
            else:
                designs={}
                for q,W in candidates.items():
                    for rule,y in [('sharp',y0),('equal',np.full(d,B/(B+d*noise)))]:
                        designs[q+'_'+rule]=W,y,bywidth(p,W,y)
                    y1,a=refine(p,W,y0,UB,B,noise)
                    designs[q+'_opt']=W,y1,a
                chosen=max(designs,key=lambda q:min(a[0]/u for a,u in zip(designs[q][2],UB)))
            elapsed=time.perf_counter()-t
            if noise:
                refit=[best(k,noise,[po,jo,anchor,designs[chosen][0]])for k in range(1,d+1)]
            plans={q:[(f,W[:,:k],y[:k],G,cs)for k,(f,G,cs)in enumerate(a,1)]for q,(W,y,a)in designs.items()}
            plans['selected']=plans[chosen]
            plans['informed']=refit
            # Preserve the strongest feasible alternative for the width-informed comparator.
            plans['adaptive']=[max(allk,key=lambda a:a[0])for allk in zip(*plans.values())]
            comp=np.array([t[0]for t in plans['adaptive']])
            for name,points in plans.items():
                gains=[0.];losses=[p.units(p.base[p.s:])];vs=[p.base[p.n:p.s].mean()]
                key=dict(fold=i,src=p.name,noisy=int(noise>0),method=name)
                for k,((f,W,y,G,cs),upper)in enumerate(zip(points,UB),1):
                    val,test=risk(p,W,y,cs)
                    assert f<=upper+2.e-7 and f>=-1.e-7,(k,upper,f)
                    assert not noise or np.sum(noise*y/(1-y))<=B+2.e-6
                    gains.append(f);losses.append(test);vs.append(val)
                    rows.append(dict(**key,k=k,upper=upper,fitgain=f,ratio=f/upper,ref=comp[k-1],test=test.mean(),val=val,scalar=k+5*min(3,k),eta=y[-1]))
                if name!='adaptive' and name!='informed' and noise:
                    assert abs(np.sum(noise*points[-1][2]/(1-points[-1][2]))-B)<2.e-5
                for label,h in law.items():
                    score=h@np.array(losses)
                    tracks.append(dict(**key,law=label,fitgain=h@gains,ratio=h@gains/(h[1:]@UB),meanloss=score.mean(),baseline=losses[0].mean(),val=h@vs,scalar=h@[k+5*min(3,k)for k in range(d+1)]))
                    if label in ('uniform','trace'):
                        for j0,z in enumerate(score):units.append(dict(**key,law=label,unit=j0,test=z))
                profiles.append(dict(**key,d=d,alpha=alpha,r=r,guarantee=r*(alpha if noise else 1),dp=lower,blocks=' '.join(str(u+1)for u in path),anchor=j+1,selected=chosen,certificate=min(gains[1:]/UB),minrel=min(gains[1:]/comp),price_seconds=costs,design_seconds=design,refine_seconds=elapsed))
            print(i,p.name,noise,chosen,profiles[-3]['certificate'],r,alpha,flush=True)
    for q,t in [('front',rows),('law',tracks),('profile',profiles),('funits',units)]:save(q+str(i),t)
if __name__=='__main__':run(int(sys.argv[1]))
