"""Whole-packet repair. Independent clips and geometries following the spike study."""
from second import *
from run import *
from itertools import combinations
from pathlib import Path as P
D=P('audio/third')
ARMS='gbp huber seed_trim median cell profile random_pair mobile_gbp static_gbp static_trim anchor'.split()
# Grounded covariance via the sum-zero gauge, removing any one of ten packets.
A,ids,W=MAIN
cov=np.stack([np.linalg.inv(A[ids!=i].T@A[ids!=i]+GAUGE) for i in range(10)])
full=np.linalg.inv(A.T@A+GAUGE)
def profiles(y):
    v=aligned(LINES,y)
    z=W@v
    J=(((z@A.T-v)**2)*(ids!=np.arange(10)[:,None])).sum(1)
    return z,np.round(J,9)
def probe(y,z,J,kind):
    i,j=np.argsort(J,kind='stable')[:2]
    d=np.round(z[i]-z[j],9)
    if np.ptp(d)==0 or kind=='random_pair':return 0,6
    return int(np.argmin(d)),int(np.argmax(d))
def update(z,J,i,j,v):
    b=cov[:,:,j]-cov[:,:,i]
    g=2+b[:,j]-b[:,i]
    r=v-z[:,j]+z[:,i]
    h=int(np.argmin(np.round(J+r*r/g,9)))
    return z[h]+b[h]*(r[h]/g[h])
def process(name,y,ask):
    if name=='anchor':
        i,j=np.nonzero(y[:6]!=y[6:])
        if i.size:
            u=int(i[0]);v=int(j[0]);l,r=STAR[u,[0,v]]
            if ask(l,r)!=y[u,v]:y[u]=y[u+6]
        return np.r_[0.,y[:6,1:].ravel()]
    if name=='gbp':return WBASE@y.ravel()
    if name=='static_gbp':return TRIPLE_W@y.ravel()
    if name=='static_trim':return trimmed(TRIPLE,aligned(THREE,y))
    if name=='huber':
        v=aligned(LINES,y)
        z=WBASE@v
        for _ in range(12):
            rms=np.sqrt(np.mean((A@z-v).reshape(-1,5)**2,axis=1))
            weights=np.repeat(1/np.maximum(1,rms),5)
            G=A.T*weights
            z=np.linalg.solve(G@A+GAUGE,G@v)
        return z
    if name=='seed_trim':return trimmed(MAIN,aligned(LINES,y))
    if name=='median':
        z,a,r=initial(y)
        out=nominate(a,r)
        return z if out is None else correct(z,y,out,ask(*out[0]))
    if name=='cell':
        u,delta=contrast(y)
        if abs(delta)<1.e-7:return WBASE@y.ravel()
        pair=PAIRS[u]
        return pick(y,u,delta,np.array([[0.,ask(*pair[0])]]),pair)
    x=WBASE@y.ravel()
    if np.ptp(y-x[LINES],axis=1).max()<1.e-7:return x
    z,J=profiles(y)
    i,j=probe(y,z,J,name)
    v=ask(i,j)
    if name=='mobile_gbp':
        b=full[:,j]-full[:,i]
        return x+b*(v-x[j]+x[i])/(2+b[j]-b[i])
    return update(z,J,i,j,v)

def draw(name,X,target,uq,sgn,fault):
    C=THREE if name.startswith('static') else np.vstack([STAR,STAR]) if name=='anchor' else LINES
    a,b=point(C,target,uq)
    shift=np.zeros(5)
    if fault=='joint':shift[[b,(b+1)%5]]=[12,-12]
    elif fault=='ramp':shift=np.roll(np.arange(-8,9,4),b)
    else:shift[b]=int(fault)
    return C,a,sgn*shift

def trial(frame):
    i,(leaf,clip)=frame
    rng=np.random.default_rng([64823,i])
    rows=[];traces=[]
    for env,truth,X,target,uq,sgn in simulate(81000+i,clip):
        traces.append((truth,dense(X),target,uq,sgn))
        for fault in ('0','3','12','joint','ramp'):
            for name in rng.permutation(ARMS):
                C,a,shift=draw(name,X,target,uq,sgn,fault)
                chosen=[]
                def ask(*pair):
                    chosen.extend(pair)
                    z=packet(X,np.array([pair]))
                    return z[0,1] if len(pair)==2 else z
                tic=perf_counter_ns()
                y=packet(X,C)
                y[a]+=shift-shift[0]
                z=process(name,y,ask)
                ms=(perf_counter_ns()-tic)*1e-6
                calls=len(C)+int(bool(chosen));slots=C.size+len(chosen)
                err=float(np.ptp(z-truth))
                rows.append([i,leaf,env,fault,name,ms,err,int(err<2+1e-7),calls,slots,2*(slots-calls),int(bool(chosen))+1,'-'.join(map(str,chosen))])
    return rows,traces

def getdata():
    rows=[];hashes={}
    with zipfile.ZipFile(HOME/'raw/fsdd.zip') as z:
        assert z.comment.decode()==COMMIT
        for n in sorted(z.namelist()):
            if '/recordings/' not in n or not n.endswith('.wav'):continue
            if int(n.split('_')[-1][:-4]) not in range(10,15):continue
            dat=z.read(n)
            leaf=P(n).name
            hashes[leaf]=hashlib.sha256(dat).hexdigest()
            rate,clip=wavfile.read(BytesIO(dat));assert rate==8000
            rows.append((leaf,clip.astype(float)))
    assert len(rows)==len(hashes)==300
    D.mkdir(exist_ok=True)
    (D/'manifest.json').write_text(json.dumps(hashes,indent=1))
    return rows
def warm3():
    trial((10001,('warmup',None)))
if __name__=='__main__':
    rows=getdata()
    print(next(x for x in P('/proc/cpuinfo').read_text().splitlines() if x.startswith('model name')),flush=True)
    frames=[]
    with (D/'perclip.csv').open('w') as f,multiprocessing.get_context('spawn').Pool(3,initializer=warm3) as pool:
        w=csv.writer(f);w.writerow('i clip env fault policy ms osc pass calls slots bytes waves probe'.split())
        for i,(v,trace) in enumerate(pool.imap(trial,enumerate(rows),chunksize=2)):
            w.writerows(v);frames.extend(trace)
            if i%50==0:print(i,flush=True)
    a,b,c,d,e=zip(*frames)
    np.savez_compressed(D/'audit.npz',truth=a,lag=np.asarray(b,np.int8),target=c,uq=d,sign=e)
    print('PASS',len(frames))
