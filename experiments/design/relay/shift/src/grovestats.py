from grovecore import *
from collections import defaultdict
import hashlib
def samples(seed,n,i,reps=10000):
    g=np.random.default_rng(seed)
    if i<6:
        per=40 if i==0 else 200
        return np.column_stack([g.integers(t,t+per,size=(reps,per))for t in range(0,n,per)])
    if i==6:return g.integers(n,size=(reps,n))
    return ((g.integers(n,size=(reps,(n+2)//3,1))+np.arange(3))%n).reshape(reps,-1)[:,:n]
def run(i):
    data=defaultdict(lambda:defaultdict(list));out=[];means=[]
    for kind in ['units','aunits','runits','fitunits','funits','cunits','sunits']:
        tags=[i]
        if kind in ['runits','fitunits']:
            if i not in [0,6,7,8]:continue
            tags=[3*[0,6,7,8].index(i)+k for k in range(3)]
        for ix in tags:
            for r in csv.DictReader(open(ROOT/('grove-'+kind+str(ix)+'.csv'))):
                assert int(r['fold'])==i
                m=r['method'];law=r.get('law','direct')
                if kind=='fitunits':m='old'+r['k']+'_'+m
                if kind=='runits':m=r['policy']+'_'+m
                case='direct'if law=='direct' else 'n'+r.get('noisy','1')+'_'+law
                data[case,m][int(r['unit'])].append((r['src'],r.get('seed',''),float(r['test'])))
    z={}
    n=len(data['direct','joint']);idx=samples(848641+i,n,i)
    for (case,m),rec in data.items():
        assert len(rec)==n
        for u in rec:
            assert len({(s,h)for s,h,x in rec[u]})==len(rec[u])
            assert len(rec[u])==(6 if i<=6 else 1)*(3 if any(h for s,h,x in rec[u]) else 1)
        a=np.array([np.mean([e[2]for e in rec[j]])for j in range(n)])
        z[case,m]=a
        means.append(dict(fold=i,case=case,method=m,n=n,test=a.mean()))
    freq=np.zeros((len(idx),n))
    for j in range(len(idx)):freq[j]=np.bincount(idx[j],minlength=n)/n
    def compare(case,primary):
        if (case,primary)not in z:return
        for (c,k),v in z.items():
            if c!=case or k==primary:continue
            a=z[case,primary];diff=v-a;reps=freq@diff
            lo,hi=np.quantile(reps,[.025,.975])
            out.append(dict(fold=i,case=case,primary=primary,comparison=k,units=n,loss=a.mean(),other=v.mean(),gain=diff.mean(),
                            lo=lo,hi=hi,positive=int((diff>0).sum()),negative=int((diff<0).sum())))
    for name in ('joint','free_train','free_val','free_warm','joint_warm','old5_warm','old3_warm'):compare('direct',name)
    for law in ('uniform','trace'):
        compare('n0_'+law,'selected')
        for name in ('selected','cap','full'):compare('n1_'+law,name)
    save('mean'+str(i),means);save('pairs'+str(i),out)
if __name__=='__main__':run(int(sys.argv[1]))
