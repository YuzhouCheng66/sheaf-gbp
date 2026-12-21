from groveflag import *
from scipy.optimize import linprog
import hashlib
def fresh():
    data=Path('private/groveh/uci447.zip')
    assert hashlib.sha256(data.read_bytes()).hexdigest()==next(csv.DictReader(open(ROOT/'grove-source447.csv')))['digest']
    a={}
    with zipfile.ZipFile(data)as z:
        for j in range(1,7):
            key='PS'+str(j)
            with z.open(next(k for k in z.namelist() if Path(k).name==key+'.txt'))as f:
                x=np.loadtxt(f)
            a[key]=x.reshape(2205,60,100).mean(2)
    return a
def source(a,perm=None):
    if perm is None:perm=np.arange(2205)
    return [Study((key,X[perm],[y[perm] for h,y in a.items()if h!=key],1323,1764,np.arange(441)))for key,X in a.items()]
def game(p,snr):
    d=B=p.d;v=B/snr
    C=p.l.clip(min=0)
    U=np.array([C[:k]@water(C[:k],B,v)for k in range(1,d+1)])
    ls=np.array([l for l,Q in p.cache]).clip(min=0)
    def reward(x):return (ls*x/(x+v)).sum(0).cumsum()-U
    def response(q):
        w=q[::-1].cumsum()[::-1]
        y=np.stack([water(l*w,B,v)for l in ls])
        x=v*y/(1-y)
        return x*(B/x.sum(axis=1))[:,None]
    xs=[response(q)for q in np.vstack([np.eye(d),np.full(d,1/d)])]
    best=np.inf;low=-np.inf
    for it in range(201):
        M=np.stack([reward(x)for x in xs])
        z=linprog(np.r_[np.zeros(d),1.],np.c_[M,-np.ones(len(xs))],np.zeros(len(xs)),[np.r_[np.ones(d),0]],[1.],bounds=[(0.,1.)]*d+[(None,None)],method='highs',
                  options={'primal_feasibility_tolerance':1.e-9,'dual_feasibility_tolerance':1.e-9})
        assert z.success,z.message
        a=(-z.ineqlin.marginals).clip(min=0);a/=a.sum()
        c=np.einsum('r,rij->ij',a,np.stack(xs))
        assert np.max(abs(c.sum(1)-B))<1.e-7
        low=max(low,reward(c).min())
        q=z.x[:d].clip(min=0);q/=q.sum()
        x=response(q);hi=reward(x)@q
        if hi<best:best=hi;law=q
        assert low<=best+1.e-7
        if best-low<2.e-7:break
        xs.append(x)
    return dict(lower=low,upper=best,gap=best-low,steps=it+1,law=' '.join(map(str,law)))
def run(i):
    a=subjects(i)if i<9 else source(fresh())
    out=[]
    for p in a:
        for snr in (1,4,32):
            r=game(p,snr);out.append(dict(fold=i,src=p.name,snr=snr,**r))
            print(i,p.name,snr,r['lower'],r['gap'],flush=True)
    save('game'+str(i),out)
if __name__=='__main__':run([0,6,7,8,9][int(sys.argv[1])])
