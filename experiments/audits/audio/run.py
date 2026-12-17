"""From district, run python3 -B audio/run.py --workers 3 with BLAS threads=1."""
import os
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"
from pathlib import Path
from io import BytesIO
from time import perf_counter_ns
import argparse
import csv
import hashlib
import json
import multiprocessing
import platform
import zipfile
import numpy as np
import scipy
from scipy.fft import rfft, irfft
from scipy.io import wavfile

HOME = Path(__file__).resolve().parent
COMMIT = "26eb9aaf76e81b692f806f9140c2d2777410d7a1"
Q, K, WIDTH, NFFT = 5, 25, 2048, 4096
REGIMES = (("integer", 20, .15), ("fractional", 5, .5), ("stress", -8, .8))
FAULTS = (0, 3, 12)
METHODS = ("reference", "repeat", "gbp", "huber", "trim", "den1", "den4",
           "seed", "adaptive", "adapt_gbp", "adapt_trim", "fixed_trim", "three_trim",
           "central", "central_den")
GRID = np.arange(K).reshape(Q,Q)
LINES = np.vstack([GRID, GRID.T])
THREE = np.vstack([LINES, [(np.arange(Q)*Q + (j+np.arange(Q))%Q) for j in range(Q)]])
STAR = np.column_stack([np.zeros(6, int), np.arange(1,K).reshape(6,4)])
FIXED = np.array([[0,6,12,18]])
LAGS = np.arange(-24,25)
LOW,HIGH = np.triu_indices(K,1)
EYE = np.eye(K)
GAUGE = np.ones((K,K))/K
FAULT_SCALE = 12

def inputs(source):
    rows, payload = [], []
    with zipfile.ZipFile(source) as z:
        assert z.comment.decode() == COMMIT
        for name in sorted(z.namelist()):
            if "/recordings/" not in name or not name.endswith(".wav"):
                continue
            leaf = name.rsplit("/",1)[1]
            digit, speaker, rep = leaf[:-4].split("_")
            if int(rep)>4:
                continue
            raw = z.read(name)
            rate, sig = wavfile.read(BytesIO(raw))
            assert rate==8000 and sig.ndim==1 and sig.dtype==np.int16
            rows.append((leaf,hashlib.sha256(raw).hexdigest()))
            payload.append((leaf,speaker,sig.astype(float)))
    assert len(rows)==300 and len({n for n,_ in rows})==300
    assert len(set(s for _,s,_ in payload))==6
    for j in range(300):
        payload.append(("probe-%03d"%j,"synthetic",None))
    return rows,payload

def simulate(index, clip):
    rng=np.random.default_rng([642827,index])
    if clip is None:
        sig=rng.normal(size=WIDTH)
    else:
        long=np.pad(clip,(0,max(0,WIDTH-len(clip))))
        energy=np.concatenate([[0],np.cumsum(long**2)])
        first=int(np.argmax(energy[WIDTH:] - energy[:-WIDTH]))
        sig=long[first:first+WIDTH]
    sig=sig-sig.mean()
    assert np.linalg.norm(sig)>0
    sig=sig/np.sqrt(np.mean(sig**2))
    signal=rfft(np.pad(sig,(512,0)),n=NFFT)
    delay=rng.uniform(-6,6,K)
    gain=rng.uniform(.7,1.3,(K,1))
    echo=rng.integers(4,41,(K,1))
    omega=(-2j*np.pi/NFFT)*np.arange(NFFT//2+1)
    target=int(rng.integers(K))
    quantile=rng.random()
    sign=int(rng.choice([-1,1]))
    for name,snr,alpha in REGIMES:
        truth=np.rint(delay) if name=="integer" else delay
        tf=np.exp(truth[:,None]*omega)*(1+alpha*np.exp(echo*omega))
        direct=irfft(signal*tf,n=NFFT,axis=1)
        X=gain*(direct+10**(-snr/20)*rng.normal(size=direct.shape))
        yield name,truth,X,target,quantile,sign

def phat(high,low):
    cross=high*np.conj(low)
    cross /= np.maximum(np.abs(cross),1e-12)
    corr=irfft(cross,n=NFFT,axis=-1)
    return LAGS[np.argmax(corr[...,LAGS],axis=-1)]

def dense(X):
    F=rfft(X,axis=-1)
    # Dense control can share the forward spectra across the entire array.
    return np.concatenate([phat(F[HIGH[j:j+32]],F[LOW[j:j+32]]) for j in range(0,len(LOW),32)])

def packet(X,C,attack=None):
    # No reuse of spectra across workers. Use the same lag orientation in all arms.
    F=rfft(X[C],axis=-1)
    pos=C[:,1:]>C[:,:1]
    first=F[:,:1]
    rest=F[:,1:]
    lags=phat(np.where(pos[...,None],rest,first),np.where(pos[...,None],first,rest))
    y=np.column_stack([np.zeros(len(C),int),np.where(pos,lags,-lags)])
    if attack is not None:
        a,b,shift=attack
        y[a,b]+=shift
    wire=(y[:,1:]-y[:,:1]).astype("<i2").tobytes()
    return np.column_stack([np.zeros(len(C)),np.frombuffer(wire,"<i2").reshape(len(C),-1)])

def point(C,i,u):
    rows,cols=np.nonzero(C==i)
    j=int(u*len(rows))
    return int(rows[j]),int(cols[j])

def operator(C):
    A=EYE[C]
    return (A-A.mean(axis=1,keepdims=True)).reshape(-1,K)

def inverse(A):
    return np.linalg.solve(A.T@A+GAUGE,A.T)

def prepare(groups):
    A=np.vstack([operator(C) for C in groups])
    block=np.repeat(np.arange(sum(map(len,groups))),
                    np.concatenate([np.full(len(g),g.shape[1]) for g in groups]))
    def response(d):
        subset=A*(block!=d)[:,None]
        return inverse(subset)
    W=np.stack([response(d) for d in range(block[-1]+1)])
    return A,block,W

def trimmed(sys,y):
    A,block,W=sys
    y=y.ravel()
    estimates=W@y
    residual=estimates@A.T-y
    cost=((residual**2)*(block!=np.arange(len(W))[:,None])).sum(axis=1)
    return estimates[int(np.argmin(np.round(cost,9)))]

def aligned(C,y):
    return (y-y.mean(axis=1,keepdims=True)).ravel()

def initial(y):
    A,B=y[:Q],y[Q:].T
    D=A-B
    row=A+np.median(D[:1,:]-D,axis=1)[:,None]
    col=B+np.median(D-D[:,:1],axis=0)[None,:]
    x=np.stack([row.ravel(),col.ravel()])
    res=y[None,:,:]-x[:,LINES]
    spans=np.ptp(res,axis=2)
    j=np.argmin(np.partition(spans,-2,axis=1)[:,-2])
    a=np.argmax(spans[j])
    return x[j],a,res[j,a]

def nominate(a,res,delta=6):
    if np.ptp(res)<=delta:
        return None
    marks=LINES[a,[np.argmin(res),np.argmax(res)]]
    extra=[i for i in range(K) if i not in marks][:2]
    return np.array([extra+marks.tolist()])

def correct(x,y,C,extra):
    out=x.copy()
    for i in C[0,2:]:
        votes=[]
        for L,z in ((LINES[i//5],y[i//5]),(LINES[5+i%5],y[5+i%5]),(C[0],extra[0])):
            r=z-x[L]
            votes.append(r[L==i][0]-np.median(r[L!=i]))
        out[i]+=np.median(votes)
    return out

def den(y,H,W,k):
    # Eq. 47 of Velasco et al., storing only observed unordered pairs.
    # Change-of-sparse-component tolerance and a finite 100-update budget.
    sparse=np.zeros_like(y,dtype=float)
    for _ in range(100):
        x=W@(y-sparse)
        res=y-H@x
        keep=np.argpartition(np.abs(res),-k)[-k:]
        nxt=np.zeros_like(sparse)
        nxt[keep]=res[keep]
        if np.max(np.abs(nxt-sparse))<1e-7:
            break
        sparse=nxt
    return x

MAIN=prepare([LINES])
TRIPLE=prepare([THREE])
RANDOM=prepare([LINES,FIXED])
WBASE=inverse(MAIN[0])
HEDGE=(EYE[LINES[:,1:]]-EYE[LINES[:,:1]]).reshape(-1,K)
WEDGE=inverse(HEDGE)
HALL=EYE[HIGH]-EYE[LOW]
WALL=inverse(HALL)

def solve(name,X,err):
    if name.startswith("central"):
        val=dense(X)
        e,_,shift=err
        val[e]+=shift
        wire=val.astype("<i2").tobytes()
        a=np.frombuffer(wire,"<i2").astype(float)
        z=WALL@a if name=="central" else den(a,HALL,WALL,1)
        return z,1,K,len(a),1,None
    if name in ("reference","repeat"):
        y=packet(X,STAR,err)
        count=6
        if name=="repeat":
            again=packet(X,STAR)
            diff=(y!=again).any(axis=1)
            count=12+int(diff.sum())
            if np.any(diff):
                y[diff]=np.median(np.stack([y[diff],again[diff],packet(X,STAR[diff])]),axis=0)
        return np.r_[0.,y[:,1:].ravel()],count,5*count,4*count,1+int(count==13),None
    C=THREE if name=="three_trim" else LINES
    y=packet(X,C,err)
    out=None
    waves=1
    if name=="gbp":
        x=WBASE@aligned(C,y)
    elif name=="huber":
        A=MAIN[0]
        val=aligned(C,y)
        x=WBASE@val
        for _ in range(12):
            rms=np.sqrt(np.mean((A@x-val).reshape(-1,5)**2,axis=1))
            weight=np.repeat(1/np.maximum(1,rms),5)
            B=A.T*weight
            x=np.linalg.solve(B@A+GAUGE,B@val)
    elif name in ("trim","three_trim"):
        x=trimmed(MAIN if len(C)==10 else TRIPLE,aligned(C,y))
    elif name.startswith("den"):
        x=den(y[:,1:].ravel(),HEDGE,WEDGE,int(name[-1]))
    elif name=="fixed_trim":
        out=FIXED
        extra=packet(X,out)
        x=trimmed(RANDOM,np.r_[aligned(C,y),aligned(out,extra)])
    else:
        x,a,res=initial(y)
        if name!="seed":
            out=nominate(a,res)
            if out is None:
                if name=="adapt_gbp":
                    x=WBASE@aligned(C,y)
                if name=="adapt_trim":
                    x=trimmed(MAIN,aligned(C,y))
            else:
                extra=packet(X,out)
                waves=2
                if name=="adaptive":
                    x=correct(x,y,out,extra)
                elif name=="adapt_gbp":
                    A=np.vstack([MAIN[0],operator(out)])
                    x=inverse(A)@np.r_[aligned(C,y),aligned(out,extra)]
                elif name=="adapt_trim":
                    x=trimmed(prepare([C,out]),np.r_[aligned(C,y),aligned(out,extra)])
                else:
                    raise AssertionError(name)
    call=len(C)+int(out is not None)
    size=C.size+(0 if out is None else out.size)
    return x,call,size,size-call,waves,out

def one(entry):
    index,(leaf,speaker,clip)=entry
    rng=np.random.default_rng([239084,index])
    metrics=[]
    replay=[]
    for condition,truth,X,target,uq,sign in simulate(index,clip):
        all_lags=dense(X)
        lookup=np.zeros((K,K),int)
        lookup[HIGH,LOW]=all_lags
        lookup[LOW,HIGH]=-all_lags
        for G in (LINES,THREE,STAR,FIXED):
            assert np.array_equal(packet(X,G),lookup[G,G[:,:1]])
        replay.append((truth,all_lags,target,uq,sign))
        for magnitude in FAULTS:
            attacks={}
            for name in METHODS:
                G=STAR if name in ("repeat","reference") else THREE if name=="three_trim" else LINES
                if name.startswith("central"):
                    choices=np.where((HIGH==target)|(LOW==target))[0]
                    j=choices[int(uq*len(choices))]
                    attacks[name]=int(j),0,sign*magnitude*(1 if HIGH[j]==target else -1)
                else:
                    attacks[name]=*point(G,target,uq),sign*magnitude
            for name in rng.permutation(METHODS):
                name=str(name)
                start=perf_counter_ns()
                x,calls,slots,pairs,waves,extra=solve(name,X,attacks[name])
                elapsed=(perf_counter_ns()-start)/1e6
                delta=x-truth
                osc=float(np.ptp(delta))
                rmse=float(np.sqrt(np.mean((delta[HIGH]-delta[LOW])**2)))
                check=""
                if extra is not None:
                    check="-".join(map(str,extra[0]))
                    assert np.array_equal(packet(X,extra),lookup[extra,extra[:,:1]])
                in_model=""
                if name=="adaptive":
                    spans=np.ptp(lookup[LINES,LINES[:,:1]]-truth[LINES],axis=1)
                    if magnitude:
                        spans[attacks[name][0]]=0
                    exceed=int(np.sum(spans>1+1e-9))
                    if extra is not None:
                        exceed+=int(np.ptp(lookup[extra,extra[:,:1]]-truth[extra])>1+1e-9)
                    in_model=int(exceed+int(magnitude!=0)<=1)
                    if in_model:
                        assert osc<=23+1e-8
                metrics.append((index,leaf,speaker,condition,magnitude,name,calls,slots,pairs,
                                2*pairs,waves,check,elapsed,osc,rmse,int(osc<=2+1e-8),in_model))
    return metrics,replay

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--zip",type=Path,default=HOME/"raw/fsdd.zip")
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--out",type=Path,default=HOME/"data")
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    hashes,source=inputs(a.zip)
    saved=HOME/"test.sha256"
    digest="".join(f"{s}  {name}\n" for name,s in hashes)
    if saved.exists():
        assert digest==saved.read_text()
    if a.smoke:
        source=source[:2]+source[-2:]
    a.out.mkdir(exist_ok=True,parents=True)
    (a.out/"test.sha256").write_text(digest)
    meta=dict(zip_sha256=hashlib.sha256(a.zip.read_bytes()).hexdigest(),commit=COMMIT,
              wave_manifest_sha256=hashlib.sha256(digest.encode()).hexdigest(),
              scipy=scipy.__version__,numpy=np.__version__,python=platform.python_version(),
              workers=a.workers,clips=len(source),smoke=a.smoke)
    cp=Path("/proc/cpuinfo")
    if cp.exists():
        meta["cpu"]=next((line.split(":",1)[1].strip() for line in cp.read_text().splitlines() if line.startswith("model name")),"unknown")
    (a.out/"environment.json").write_text(json.dumps(meta,indent=2)+"\n")
    print(meta,flush=True)
    rows=[]
    with (a.out/"trials.csv").open("w",newline="") as f, multiprocessing.get_context("spawn").Pool(a.workers,initializer=warmup) as pool:
        w=csv.writer(f)
        w.writerow("source clip speaker environment fault method calls slots pairs bytes waves query ms osc rmse within2 model".split())
        for i,(records,trace) in enumerate(pool.imap(one,enumerate(source),chunksize=3)):
            w.writerows(records)
            rows.extend(trace)
            if i%50==0:
                print(i,flush=True)
    truth,lag,target,uq,sign=zip(*rows)
    np.savez_compressed(a.out/"replay.npz",truth=truth,lag=np.asarray(lag,np.int8),target=target,uq=uq,sign=sign)
    from analyze import report
    report(a.out)

def warmup():
    one((10001,("warmup","synthetic",None)))

if __name__=="__main__":
    main()
