from grovealloc import *
from grovewire import benchmark
def run():
    rows=[]
    for i in (0,6,7,8):
        p=Study(next(raw(i)))
        _,w,_=build(p)
        policies={'shared3':p.fixed(3),'separate2':p.sep(),'pooled':p.plan(p.pool[:,:5]),'nested':p.nested(),
                  'joint':p.opt()[1],'free':w['free_train'][1]}
        rng=np.random.default_rng(198036+i)
        for rep in range(5):
            ix=rng.choice(p.nt,size=512,replace=p.nt<512)+p.s
            tests=list(itertools.product((1,32),policies))
            rng.shuffle(tests)
            for batch,name in tests:
                u,a,c=policies[name]
                row=benchmark(p.Z[ix],p.white@u,a,c,batch=batch,warmup=16,timeout=30)
                rows.append(dict(fold=i,src=p.name,rep=rep,method=name,**row))
            print('round',i,rep,flush=True)
    save('ipc',rows)
if __name__=='__main__':run()
