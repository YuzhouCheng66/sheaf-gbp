from groveidentity import *
from groveorder import single
from grovehydro import hydro
def run(i):
    sub=hydro()if i==9 else subjects(i)
    n=len(sub[0].counts);rng=np.random.default_rng(692100+i)
    ix=(((rng.integers(n,size=(10000,21,1))+np.arange(21))%n).reshape(-1,n)if i==9 else samples(5610+i,n,i))
    freq=np.array([np.bincount(t,minlength=n)/n for t in ix])
    scores=[];pairs=[];sources=[]
    for snr in (4,1,32):
        total={}
        for p in sub:
            B=p.d;v=B/snr
            allk=np.arange(1,B+1)
            laws=dict(uniform=np.full(B,1./B),short=np.r_[np.ones(3)/3,np.zeros(B-3)],edges=np.r_[.5,np.zeros(B-2),.5],full=np.r_[np.zeros(B-1),1.])
            for known in (0,1):
                plans=p.cache if known else [(p.l,p.pool)]
                cases=range(5)if known else [None]
                for info in (0,1):
                    name=['neither','width','identity','both'][known*2+info]
                    for label,h in laws.items():
                        f=0.;L=0.;weights=h[::-1].cumsum()[::-1]
                        for j,(l,U)in zip(cases,plans):
                            for k in np.flatnonzero(h)+1:
                                S=water(l*((allk<=k)if info else weights),B,v)[:k];W=U[:,:k]
                                f+=h[k-1]*(l[:k]@S)
                                A=W*np.sqrt(S);msg=p.X[p.s:]@A
                                for q in (range(5)if j is None else [j]):
                                    D=A.T@p.T[q]
                                    L=L+h[k-1]*(np.sum((msg@D-p.Y[q][p.s:])**2,axis=1)+np.sum((1-S)[:,None]*D**2))
                        err=p.units(L)
                        key=(label,name)
                        if key not in total:total[key]=[0.,np.zeros(n)]
                        total[key][0]+=f/len(sub);total[key][1]+=err/len(sub)
                        sources.append(dict(fold=i,src=p.name,d=B,snr=snr,law=label,design=name,fitgain=f,test=err.mean()))
            print(i,snr,p.name,flush=True)
        for (law,name),(f,e)in total.items():
            scores.append(dict(fold=i,snr=snr,law=law,design=name,fitgain=f,test=e.mean()))
        for law in laws:
            for a,b in [('width','identity'),('width','both'),('neither','width'),('neither','identity'),('identity','both')]:
                fa,ea=total[law,a];fb,eb=total[law,b]
                if (a,b)!=('width','identity'):assert fa<=fb+1.e-7
                q=ea-eb;lo,hi=np.quantile(freq@q,[.025,.975])
                pairs.append(dict(fold=i,snr=snr,law=law,before=a,after=b,fit=fb-fa,diff=q.mean(),lo=lo,hi=hi))
    save('narrow'+str(i),scores);save('nsource'+str(i),sources);save('npaired'+str(i),pairs)
    if i==9:
        order=[];units=[]
        for p in sub:
            a,u=single(p,dict(fold=i,src=p.name,priority=0));order.extend(a);units.extend(u)
        save('horder',order);save('hunits',units)
if __name__=='__main__':run([0,6,7,8,9][int(sys.argv[1])])
