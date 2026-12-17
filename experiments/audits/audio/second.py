"""Fresh follow-up, designed after seeing the first audio run."""
from run import *
from functools import lru_cache
TRIPLE_W=inverse(TRIPLE[0])
NAMES=['gbp','trim','three_gbp','three_trim','adaptive','den1','den4','reference','anchor_pair','target','trigger2','midpoint','untargeted','extra_gbp']

def membership(source):
    rows=[]; hashes=[]
    with zipfile.ZipFile(source) as z:
        assert z.comment.decode()==COMMIT
        for name in sorted(z.namelist()):
            if '/recordings/' not in name or not name.endswith('.wav'):continue
            leaf=Path(name).name
            if int(leaf.split('_')[-1][:-4]) not in range(5,10):continue
            raw=z.read(name)
            rate,s=wavfile.read(BytesIO(raw))
            assert rate==8000 and s.ndim==1
            rows.append((leaf,s.astype(float)))
            hashes.append((leaf,hashlib.sha256(raw).hexdigest()))
    assert len(rows)==300 and len(set(n for n,_ in rows))==300
    return rows,hashes

def contaminate(y,err,C):
    a,b,h,joint=err
    y=y.copy()
    y[a,b]+=h
    if joint:y[a,(b+1)%5]-=h
    return y-y[:,:1]

def get(X,C,err):
    # Each fake changes the payload before conversion to reference contrasts.
    y=packet(X,C)
    if err is not None:
        y=contaminate(y,err,C)
        assert np.array_equal(y,y.astype('<i2'))
    return y

U=np.eye(25).reshape(25,5,5)
INFL=WBASE[:,:25]  # WBASE annihilates packet origins
PAIRS=np.array([[[u,((u//5+1)%5)*5+(u+1)%5]] for u in range(25)])
EXTRAS=[inverse(np.vstack([MAIN[0],operator(C)])) for C in PAIRS]
def contrast(y):
    d=y[:5]-y[5:].T
    d-=d.mean(axis=0)
    d-=d.mean(axis=1)[:,None]
    u=int(np.argmax(abs(d)))
    return u,d.flat[u]/.64

def pick(y,u,h,extra,pair):
    # Two fitted scores in gauges differing only at u.
    row=WBASE@y.ravel()-h*INFL[:,u]
    if extra is not None:
        i,j=pair[0]
        v=extra[0,1]-(row[j]-row[i])
        pred=h*(int(j==u)-int(i==u))
        if abs(v-pred)<abs(v):row[u]+=h
    return row

def run_one(name,X,err):
    a,b,h,joint=err
    if name=='anchor_pair':
        y=get(X,np.vstack([STAR,STAR]),err)
        e=y[:6]!=y[6:]
        if not e.any():return np.r_[0.,y[:6,1:].ravel()],12,60,48,1
        i,j=np.argwhere(e)[0]
        pair=STAR[i:i+1,[0,j]]
        v=packet(X,pair)
        if v[0,1]!=y[i,j]:y[i]=y[i+6]
        return np.r_[0.,y[:6,1:].ravel()],13,62,49,2
    if name in ('reference','gbp','trim','three_trim','adaptive','den1','den4') and not joint:
        return solve(name,X,err[:3])[:5]
    C=THREE if name.startswith('three') else STAR if name=='reference' else LINES
    y=get(X,C,err)
    if name=='reference':return np.r_[0.,y[:,1:].ravel()],6,30,24,1
    if name=='three_gbp':return TRIPLE_W@y.ravel(),15,75,60,1
    if name=='three_trim':return trimmed(TRIPLE,aligned(C,y)),15,75,60,1
    if name=='trim':return trimmed(MAIN,aligned(C,y)),10,50,40,1
    if name=='gbp':return WBASE@y.ravel(),10,50,40,1
    if name.startswith('den'):return den(y[:,1:].ravel(),HEDGE,WEDGE,int(name[-1])),10,50,40,1
    if name=='adaptive':
        x,a,r=initial(y)
        out=nominate(a,r)
        if out is None:return x,10,50,40,1
        return correct(x,y,out,packet(X,out)),11,54,43,2
    u,delta=contrast(y)
    if abs(delta)<1.e-7 or (name=='trigger2' and abs(delta)<2-1.e-7):return WBASE@y.ravel(),10,50,40,1
    if name=='midpoint':
        v=pick(y,u,delta,None,None)
        v[u]+=delta/2
        return v,10,50,40,1
    pair=PAIRS[0 if name=='untargeted' else u]
    v=packet(X,pair)
    if name=='extra_gbp':x=EXTRAS[u]@np.r_[y.ravel(),v.ravel()]
    else:x=pick(y,u,delta,v,pair)
    return x,11,52,41,2

def block(item):
    j,(leaf,clip)=item
    rng=np.random.default_rng([731401,j])
    rows=[];replay=[]
    for env,truth,X,target,z,sign in simulate(71000+j,clip):
        lags=dense(X)
        replay.append((truth,lags,target,z,sign))
        for fault in ['0','3','12','joint']:
            h=sign*(12 if fault=='joint' else int(fault))
            for name in rng.permutation(NAMES):
                C=THREE if name.startswith('three') else STAR if name in ('reference','anchor_pair') else LINES
                a,b=point(C,target,z)
                # In the repeat arm the same source channel has twice the incidences.
                if name=='anchor_pair':a,b=point(np.vstack([STAR,STAR]),target,z)
                err=(a,b,h,fault=='joint')
                tick=perf_counter_ns()
                x,calls,slots,pairs,waves=run_one(name,X,err)
                ms=(perf_counter_ns()-tick)/1e6
                e=float(np.ptp(x-truth))
                rows.append([j,leaf,env,fault,name,ms,e,int(e<=2+1e-7),calls,slots,pairs*2,waves])
    return rows,replay

def warm():
    block((10001,('warmup',None)))

if __name__=='__main__':
    rows,hashes=membership(HOME/'raw/fsdd.zip')
    data=HOME/'follow';data.mkdir(exist_ok=True)
    (data/'manifest.json').write_text(json.dumps(hashes,indent=1))
    print(next(x for x in Path('/proc/cpuinfo').read_text().splitlines() if x.startswith('model name')),flush=True)
    traces=[]
    with (data/'perclip.csv').open('w') as f,multiprocessing.get_context('spawn').Pool(3,initializer=warm) as pool:
        w=csv.writer(f);w.writerow('i clip env fault policy ms osc pass calls slots bytes waves'.split())
        for i,(res,trace) in enumerate(pool.imap(block,enumerate(rows),chunksize=3)):
            w.writerows(res);traces.extend(trace)
            if i%50==0: print(i,flush=True)
    a,b,c,d,e=zip(*traces)
    np.savez_compressed(data/'audit.npz',truth=a,lag=np.asarray(b,np.int8),target=c,uq=d,sign=e)
    print('COMPLETE',len(traces),flush=True)
