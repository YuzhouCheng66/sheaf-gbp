"""Analyze and validate the raw listwise trial. Run from district/ with NumPy."""
from pathlib import Path as P
import csv, sys, json, time, itertools, hashlib
import numpy as np
from listwise import N,GROUPS,FULL,walk
from cover import fit, gaussian_candidates, exact_list

BASE=P('context')
G=np.array(GROUPS)
LABELS={
    'gbp':'Block GBP','trim':'Trim one packet','plurality':'Plurality','borda':'Borda',
    'swap':'GBP, half-turn','both':'GBP, two orders','window':'Sliding window',
    'direct':'Ten at once','rot':'Ten, two orders'}
ARMS={a:('initial',) for a in ('gbp','trim','plurality','borda')}
ARMS.update(swap=('shift',),both=('initial','shift'),window=('window',),direct=('direct',),rot=('direct','half'))
# Each simple cycle once, modulo choice of starting vertex and reversal.
CYCLES=[]
for n in range(3,6):
    for s in itertools.permutations(range(5),n):
        if min(s)==s[0] and s[1]<s[-1]:
            CYCLES.append((s,tuple(zip(s,s[1:]+s[:1]))))
assert len(CYCLES)==37
INC={}
for a,b in itertools.permutations(range(5),2):
    inter=set(GROUPS[a]) & set(GROUPS[b])
    assert len(inter)==1
    INC[a,b]=GROUPS[a].index(inter.pop())
def noise(y):
    # First entry forbids deletion. The remaining five each drop one packet.
    d={(a,b):float(y[a,m])-float(y[b,INC[b,a]]) for (a,b),m in INC.items()}
    cycle=[(s,abs(sum(d[e] for e in edges))/len(s)) for s,edges in CYCLES]
    return [max(w for s,w in cycle if bad not in s) for bad in range(-1,5)]
def top(x):
    return tuple(sorted(np.argsort(-np.round(x,10),kind='stable')[:2].tolist()))
def vote(y,weighted):
    a=np.zeros(10)
    for s,v in zip(G,y):
        j=np.argsort(-v,kind='stable')
        if weighted:a[s[j]]+=np.arange(3,-1,-1)
        else:a[s[j[0]]]+=1
    return top(a)
def read(data):
    ys=lambda name:np.array([c['scores'] for c in data[name]],float)
    y=ys('initial')
    u=np.roll(ys('shift'),2,axis=1)
    v=ys('direct')[0]
    p=np.roll(ys('half')[0],5)
    def window():
        order=FULL.copy()
        for start,c in zip((6,4,2,0),data['window']):
            order[start:start+4]=[i for _,i in sorted(zip((-s for s in c['scores']),order[start:start+4]))]
        return tuple(sorted(order[:2]))
    return y,u,dict(gbp=lambda:top(fit(G,y)),trim=lambda:top(gaussian_candidates(G,y,1,True)),
               plurality=lambda:vote(y,False),borda=lambda:vote(y,True),
               swap=lambda:top(fit(G,u)),both=lambda:top(fit(G,(y+u)/2)),
               direct=lambda:top(v),rot=lambda:top((v+p)/2),window=window)
def validate_calls(calls,i):
    assert all(len(calls[k])==n for k,n in {'initial':5,'shift':5,'direct':1,'half':1,'window':4}.items())
    order=['direct','half','initial','shift','window']
    moves=order[i%len(order):]+order[:i%len(order)]
    it=iter(p for key in moves for p in calls[key])
    def verify(_row,ids):
        p=next(it)
        assert p['ids']==ids and len(p['scores'])==len(ids) and np.isfinite(p['scores']).all()
        assert len(p['sha256'])==64 and p['ns']>0 and p['nt']>0 and p['out']==1
        return p
    assert walk([],verify,i)==calls and next(it,None) is None
def getdata():
    src=P('private/hot.json')
    items={}; by=[]
    for f in sorted((BASE/'runs').glob('???.json')):
        z=json.loads(f.read_text())
        assert z['N']==N and int(f.stem)==z['k']
        assert set(map(int,z['items']))==set(range(z['k'],N,z['n']))
        by.append((z['meta'],z['data'],z['n']))
        for i,d in z['items'].items():
            i=int(i)
            assert i not in items
            validate_calls(d,i)
            items[i]=d
    assert len(items)==N and sorted(items)==list(range(N)),(len(items),N)
    assert all(z==by[0] for z in by) and len(by)==by[0][2]
    if src.exists():
        assert hashlib.sha256(src.read_bytes()).hexdigest()==by[0][1]
    return [items[i] for i in range(N)],by[0][0]
def writecsv(name,rows):
    with (BASE/name).open('w',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
def measure(c):
    # Isolated readout only, warm, 7 repeated blocks on the scoring CPU.
    c()
    times=[]
    for _ in range(7):
        tic=time.perf_counter_ns()
        for j in range(6):c()
        times.append((time.perf_counter_ns()-tic)/6000)
    return float(np.median(times))
def main():
    time_readout='--timing' in sys.argv
    records,meta=getdata()
    with np.load('results/hot-keys.npz') as arr:
        r=arr['relevance'][:N]
        ids=arr['uid'][:N]
    assert r.shape==(N,10) and (r.sum(1)==2).all()
    assert np.isin(r,[0,1]).all()
    groups,inv=np.unique(ids,return_inverse=True)
    rng=np.random.default_rng(584813)
    boot=rng.multinomial(len(groups),np.full(len(groups),1/len(groups)),size=5000)[:,inv]
    def ci(x):
        z=boot@np.asarray(x)/boot.sum(1)
        return np.percentile(z,[2.5,97.5]).tolist()
    decisions=[]; diagnostics=[]
    latency={a:[] for a in ARMS}
    for i,calls in enumerate(records):
        y,u,func=read(calls)
        out={a:f() for a,f in func.items()}
        winners=lambda Y:G[np.arange(len(Y)),Y.argmax(1)]
        raw=noise(y);swapped=noise(u)
        rounded=np.rint(128*y).astype('int64')
        code=noise(rounded)
        assert (min(code[1:])==0)==bool(exact_list(G,rounded,1))
        # A tie in the reported logits is broken by document index.
        diagnostics.append(dict(i=i,eps0=raw[0],eps1=min(raw[1:]),eps1shift=min(swapped[1:]),
              eps1code=min(code[1:])/128, local_flips=int((winners(y)!=winners(u)).sum()),
              packet_drift=float(np.median(np.ptp(y-u,axis=1))),
              gbp_flip=int(out['gbp']!=out['swap']),ten_flip=int(out['direct']!=top(np.roll(calls['half'][0]['scores'],5)))))
        for a,fam in ARMS.items():
            ts=[p for name in fam for p in calls[name]]
            docs=list(out[a]);hits=int(r[i,docs].sum())
            if time_readout: latency[a].append(measure(func[a]))
            decisions.append(dict(i=i,arm=a,j=docs[0],k=docs[1],hits=hits,both=int(hits==2),
               calls=len(ts),items=sum(len(p['ids']) for p in ts),input=sum(p['nt'] for p in ts),
               output=len(ts),tokens=sum(p['nt']+p['out'] for p in ts),ns=sum(p['ns'] for p in ts)))
    if time_readout:
        (BASE/'readout.json').write_text(json.dumps(latency,indent=1)+'\n')
    elif (BASE/'readout.json').exists():
        latency=json.loads((BASE/'readout.json').read_text())
    assert all(len(v)==N for v in latency.values()),'First run should specify --timing'
    writecsv('decisions.csv',decisions)
    writecsv('diagnostics.csv',diagnostics)
    arr=lambda a,key:np.array([d[key] for d in decisions if d['arm']==a])
    aux=lambda k:np.array([z[k] for z in diagnostics])
    arms={}
    for a in ARMS:
        both=100*arr(a,'both')
        diff=both-100*arr('gbp','both')
        arms[a]=dict(complete=int(both.sum()/100),both=float(both.mean()),both_ci=ci(both),
            recall=float(50*arr(a,'hits').mean()),token_mean=float(arr(a,'tokens').mean()),
            input=int(arr(a,'input').sum()),output=int(arr(a,'output').sum()),
            calls=int(arr(a,'calls')[0]),items=int(arr(a,'items')[0]),
            mean_s=float(arr(a,'ns').mean()/1e9),median_s=float(np.median(arr(a,'ns'))/1e9),
            p95_s=float(np.percentile(arr(a,'ns'),95)/1e9),readout_us=float(np.median(latency[a])),
            delta_gbp=float(diff.mean()),delta_gbp_ci=ci(diff),wins=int((diff>0).sum()),losses=int((diff<0).sum()))
    D=dict(N=N,groups=len(groups),code_ok=int((aux('eps1code')==0).sum()),
           raw_ok=int((aux('eps1')<1e-9).sum()),
           within_grid=int((aux('eps1')<=1/128+1e-9).sum()),
           within_one=int((aux('eps1')<=1).sum()),median0=float(np.median(aux('eps0'))),
           median1=float(np.median(aux('eps1'))),quartiles=np.percentile(aux('eps1'),[25,75]).tolist(),
           min1=float(aux('eps1').min()),shift_median1=float(np.median(aux('eps1shift'))),
           shift_median_contrast=float(np.median(aux('packet_drift'))),
           local=int(aux('local_flips').sum()),gbp=int(aux('gbp_flip').sum()),direct=int(aux('ten_flip').sum()))
    data=dict(meta=meta,diag=D,arms=arms)
    (BASE/'report.json').write_text(json.dumps(data,indent=1,allow_nan=False)+'\n')
    print(json.dumps(D,indent=1))
    for a,r in arms.items():print(a,*(f"{r[k]:.3f}" for k in ('both','recall','token_mean','mean_s','readout_us')),r['delta_gbp_ci'])
    row=[]
    for a,title in LABELS.items():
        z=arms[a]
        row.append(f"{title} & {z['both']:.2f} & {z['recall']:.2f} & {z['calls']} & {z['items']} & "
                   f"{z['token_mean']:.1f} & {z['mean_s']:.2f} & {z['readout_us']:.1f} "+r"\\")
    (BASE/'rows.tex').write_text('\n'.join(row)+'\n')
if __name__=='__main__':main()
