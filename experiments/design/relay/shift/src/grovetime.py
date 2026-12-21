from grovepool import *
def run(i):
    data=[];rng=np.random.default_rng(99177+i)
    for p in subjects(i):
        d=p.d;B=d;v=d/4
        def upper():
            l=majorant(np.array([price(p,k) for k in range(1,d+1)]))
            return np.array([water(l[:k],B,v)@l[:k]for k in range(1,d+1)])
        ub=upper()
        for rep in range(-1,7):
            for name in rng.permutation(['cap','full','refine','refine_with_price']):
                start=time.perf_counter()
                l,W=eig(sum(p.H))
                if name.startswith('refine'):
                    M=ub if name=='refine'else upper()
                    y,a=refine(p,W,protect(d,B,v)[0],M,B,v)
                else:
                    y=pooled(l.clip(min=0),B,v,3 if name=='cap'else d)[2]
                    a=bywidth(p,W,y)
                tm=time.perf_counter()-start
                if rep>=0:
                    data.append(dict(fold=i,src=p.name,rep=rep,method=name,seconds=tm,
                        bound=min(z[0]/u for z,u in zip(a,ub)),active=sum(y>1e-8)))
        print(i,p.name,flush=True)
    save('timing'+str(i),data)
if __name__=='__main__':run([0,6,7,8][int(sys.argv[1])])
