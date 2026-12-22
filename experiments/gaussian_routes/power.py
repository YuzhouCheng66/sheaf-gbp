"""New nonlinear scalar prediction check. See POWER.md and the UCI citation."""
import os
from hashlib import sha256
from io import BytesIO
from itertools import product
from pathlib import Path
from zipfile import ZipFile
import json
import xml.etree.ElementTree as ET

import numpy as np
import logscore
from logscore import ridge, score

HASH = "cc7b2a4977c0a44e8221c91d9a7e5746b3c68186cff7e5c61c70af6432b98c7a"


def dataset():
    raw = Path(os.environ['POWER_ZIP']).read_bytes()
    assert sha256(raw).hexdigest() == HASH
    with ZipFile(BytesIO(raw)) as z:
        sheet = z.read('CCPP/Folds5x2_pp.xlsx')
    with ZipFile(BytesIO(sheet)) as z:
        labels = [''.join(t.itertext()) for t in ET.fromstring(z.read('xl/sharedStrings.xml'))]
        table = ET.fromstring(z.read('xl/worksheets/sheet1.xml'))
        rows = []
        for row in table.findall('.//{*}row'):
            cells = [a for a in row.findall('{*}c') if a.find('{*}v') is not None]
            if not cells:
                continue
            assert [a.get('r')[0] for a in cells] == list('ABCDE')
            rows.append([labels[int(c.findtext('{*}v'))] if c.get('t')=='s'
                         else float(c.findtext('{*}v')) for c in cells])
    print(rows[0],len(rows),flush=True)
    assert rows[0]==['AT','V','AP','RH','PE'] and len(rows)==9569
    return np.array(rows[1:])[:,[0,2,1,3,4]]


def transform(x):
    u = x[:,:4].reshape(-1,2,2)
    t = np.tanh(u/3.)
    z = np.concatenate([t,t*t,t[:,:,:1]*t[:,:,1:]],axis=2)
    c = 1./(1.+u*u)
    v = np.concatenate([c,1.-c],axis=2)
    return u,z,v,x[:,-1]


def inputs(f,z,v):
    h0, ah, j0, aj, info = f
    h = (z*ah).sum(axis=2)
    j = (v*aj).sum(axis=2)
    hl = -abs(ah).sum(axis=1)+np.maximum(0.,ah[:,2:4]).sum(axis=1)
    hu = abs(ah).sum(axis=1)+np.minimum(0.,ah[:,2:4]).sum(axis=1)
    jl = np.minimum(aj[:,:2],aj[:,2:]).sum(axis=1)
    ju = np.maximum(aj[:,:2],aj[:,2:]).sum(axis=1)
    rh,rj = (hu-hl).max(),(ju-jl).max()
    assert min(rh,rj,j0)>0 and ((h>=hl-1.e-12)&(h<=hu+1.e-12)).all()
    assert ((j>=jl-1.e-12)&(j<=ju+1.e-12)).all()
    return h0+hl.sum(),h-hl,rh,j0+jl.sum(),j-jl,rj


def finite(x,r,b,coins):
    step = r/((1<<b)-1)
    v = np.clip(x/step,0,(1<<b)-1)
    i = np.floor(v)
    f = v-i
    if coins is not None:
        f = np.rint(f*(1<<coins))/(1<<coins)
    return (i[:,None]+[0.,1.])*step,np.stack([1.-f,f],axis=1),step


def split(x,r,a):
    # Fine bits (Y) are split into two blocks of equal length.
    T = 1<<a
    t = 1<<(a//2)
    z = np.minimum(np.floor(T*T*x/r),T*T-1).astype(np.int64)
    assert (z>=0).all()
    X,Y = z//T,z%T
    fields = np.column_stack([Y//t,Y%t])
    packet = t*X[:,None]+fields
    assert packet.max()<T*t
    return r*((packet//t)/T+2.*(packet%t)*[t,1]/(T*T))


def stats(H,J,y,hq,jq,prob,noise,guard,lower,bits):
    # H,J and their quantized counterparts refer to latent, not head, fields.
    M = H/J
    P = J/(1.+noise*J)
    reported = jq/(1.+noise*jq)
    applied = min(guard,.5*lower/(1.+noise*lower))
    # The correction preserves hq/(1+noise*jq).
    Q = reported-applied
    assert Q.min()>0 and np.all(prob>=0)
    assert np.max(abs(prob.sum(axis=1)-1))<1.e-14
    m = hq/((1.+noise*jq)*Q)
    def avg(t):
        return (prob*t).sum(axis=1)
    p = P[:,None]
    diff = Q-p
    a = diff/p
    k = avg(.5*(a-np.log1p(a)+Q*(m-M[:,None])**2))
    loss = score(y[:,None],m,Q)-score(y,M,P)[:,None]
    err = avg((m-y[:,None])**2)
    # The conditional expected log ratio at response M+s is
    # k + gap/(2P) + lin*s - gap*s^2/2.
    gap = -avg(diff)
    lin = avg(Q*(M[:,None]-m))
    constant = k+.5*gap/P
    actual = avg(loss)
    expanded = constant+lin*(y-M)-.5*gap*(y-M)**2
    difference = float(np.max(abs(actual-expanded)))
    assert difference < 1.e-9
    bad = (gap<0)|((gap==0)&(lin!=0))
    worst = constant+.5*lin**2/np.where(gap>0,gap,1.)
    assert np.all(worst[~bad]+1.e-10>=actual[~bad])
    sample = loss[prob>0]
    weights = prob[prob>0]
    order = np.argsort(sample)
    cdf = np.cumsum(weights[order])
    quantiles = [float(sample[order[np.searchsorted(cdf,z*cdf[-1])]]) for z in (.5,.95,.99,1.)]
    return dict(guard=float(applied),capped=bool(applied<guard),bad=int(bad.sum()),
                measured=float(actual.mean()),kl=float(k.mean()),mse=float(err.mean()),
                worst=None if bad.any() else float(worst.mean()),single=quantiles,
                peak=(16+(120*bits*2+7)//8)/15,field_bits=bits,error=difference)

def evaluate(data,y,noise):
    h0,h,rh,j0,j,rj = data
    H = np.repeat(h0+h.sum(axis=1),2)
    J = np.repeat(j0+j.sum(axis=1),2)
    y = np.repeat(y,2)
    M = H/J
    ref = [float(score(y,M,J/(1.+noise*J)).mean()),float(((y-M)**2).mean())]
    ht,jt = h.ravel(),j.ravel()
    hoff,joff = (H-ht)[:,None],(J-jt)[:,None]
    all_modes = {}
    for mode in ('near','exact','exact_guard','finite','finite_guard','two','two_guard'):
        records=[]
        for b in range(5,17):
            f = mode.split('_')[0]
            coins = dict(near=0,exact=None,finite=b,two=2)[f]
            vals,hp,dh = finite(ht,rh,b,coins)
            prcs,jp,dj = finite(jt,rj,b,coins)
            ix,iy = zip(*product((0,1),repeat=2))
            prob = hp[:,ix]*jp[:,iy]
            guard = (dj/(1<<coins) if coins is not None else 0.)+dh**2
            if not mode.endswith('_guard'):
                guard = 0.
            row = stats(H,J,y,hoff+vals[:,ix],joff+prcs[:,iy],prob,
                        noise,guard,j0,b)
            if mode.endswith('_guard'):
                assert row['bad']==0
            records.append(row)
        all_modes[mode]=records
    records=[]
    for a in (4,6,8,10):
        prob = np.full((len(ht),2),.5)
        row = stats(H,J,y,hoff+split(ht,rh,a),joff+split(jt,rj,a),prob,
                    noise,(rj+rh**2)*2.**(-2*a),j0,3*a//2)
        assert not row['bad']
        row['a']=a
        records.append(row)
    all_modes['one_shared']=records
    return ref,all_modes


def run(rows,i):
    halves = np.split(rows,2)
    train,test = halves[i],halves[1-i]
    taken = set(map(tuple,test[:,:4]))
    train = train[[tuple(row[:4]) not in taken for row in train]]
    mu,sd = train.mean(axis=0),train.std(axis=0)
    x,z,v,y = transform((train-mu)/sd)
    xt,zt,vt,yt = transform((test-mu)/sd)
    # The shared fitter defaults to seven joints in the torque task.
    sites = logscore.N
    try:
        logscore.N = z.shape[1]
        f = logscore.fit(z,v,y)
    finally:
        logscore.N = sites
    h0,h,rh,j0,j,rj = inputs(f,z,v)
    m = (h0+h.sum(axis=1))/(j0+j.sum(axis=1))
    noise = float(max(1.e-5,.1*((y-m)**2).mean()))
    reference,table = evaluate(inputs(f,zt,vt),yt,noise)
    def base(a,b):
        return ridge(a,y[:,None],b,yt[:,None])[0].tolist()
    print(i,len(train),noise,reference,table['finite_guard'][-1],flush=True)
    return dict(fold=i,n=len(test),train=len(train),noise=noise,fit=f[-1],rh=float(rh),
                rj=float(rj),lower=float(j0),base=reference,linear=base(x,xt),
                expanded=base(z,zt),table=table)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Enable assertions')
    x=dataset()
    Path('power.json').write_text(json.dumps([run(x,k) for k in range(2)],indent=2,allow_nan=False)+'\n')
