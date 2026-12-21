from groveflag import *
from grovestats import samples
def run(i):
    rows=[];means=[];pairs=[]
    sub=subjects(i)
    n=len(sub[0].counts);ix=samples(10111+i,n,i)
    freq=np.array([np.bincount(a,minlength=n)/n for a in ix])
    for snr in [32,4,1]:
        saved={}
        for p in sub:
            B=p.d;v=B/snr
            # weighted sum of all forecasts equals expected random-client loss by construction
            for known in (0,1):
                plans=p.cache if known else [(p.l,p.pool)]
                cases=range(5) if known else [None]
                for width in (0,1):
                    label=['neither','width','identity','both'][known*2+width]
                    for k in range(1,B+1):
                        f=0;L=0
                        for j,(l,Q)in zip(cases,plans):
                            w=np.arange(B,0,-1)if width==0 else (np.arange(B)<k).astype(float)
                            eta=water(l*w,B,v)[:k];W=Q[:,:k]
                            f+=l[:k]@eta
                            A=W*np.sqrt(eta)
                            msg=p.X[p.s:]@A
                            for q in (range(5)if j is None else [j]):
                                R=A.T@p.T[q]
                                L=L+np.sum((msg@R-p.Y[q][p.s:])**2,axis=1)+np.sum((1-eta)[:,None]*R**2)
                        loss=p.units(L)
                        rows.append(dict(fold=i,src=p.name,snr=snr,design=label,k=k,d=B,fit=f,test=loss.mean()))
                        for group in (['mean','last']if k==B else ['mean']):
                            key=(group,label)
                            if key not in saved:saved[key]=[0.,np.zeros(n)]
                            z=1./len(sub)/(B if group=='mean'else 1.)
                            saved[key][0]+=z*f;saved[key][1]+=z*loss
            print(i,snr,p.name,flush=True)
        for (group,name),(fit,err)in saved.items():
            means.append(dict(fold=i,snr=snr,law=group,design=name,fitgain=fit,test=err.mean()))
        for group in ['mean','last']:
            for x,y in [('neither','width'),('neither','identity'),('identity','both'),('width','both'),('width','identity')]:
                a,u=saved[(group,x)];b,z=saved[(group,y)]
                if group=='mean' and x!='width':assert b>=a-1e-7
                lo,hi=np.quantile(freq@(u-z),[.025,.975])
                pairs.append(dict(fold=i,snr=snr,law=group,before=x,after=y,gain=b-a,diff=(u-z).mean(),lo=lo,hi=hi))
    for name,a in [('notices',rows),('noticeavg',means),('noticepair',pairs)]:save(name+str(i),a)
if __name__=='__main__':run([0,6,7,8][int(sys.argv[1])])
