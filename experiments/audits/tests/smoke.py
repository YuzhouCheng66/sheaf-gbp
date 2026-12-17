from panel import *
from cover import *
for k,t in [(10,1),(25,1),(25,2),(25,3),(25,4)]:
    for i in range(18):
        x=np.random.default_rng(i).integers(-4,8,k)*50
        for w in WORLDS:
            for name in METHODS:
                if t>=3 and name in ('static','trim','matched'): continue
                service=Service(x,np.ones(k),w,t,i,name in ('direct','absolute'))
                z=decode(name,k,t,service)
                if name in ('gbp','huber','direct','trim') and w!='clean':continue
                assert chosen(order(z),k)==chosen(order(x),k),(name,k,t,i,w,z,x)
                if name!='top':assert np.ptp(z-x)<1e-6
    print('passed',k,t)
