"""Independent replay using explicit packet offsets and label-level difference constraints.
No model or private data are required unless --tokens is set. No output files are changed."""
from pathlib import Path as P
from itertools import combinations
import numpy as np
import csv, json, hashlib, sys, os

B=P("context")
load=lambda f:json.loads((B/f).read_text())
S=[[j for j,edge in enumerate(combinations(range(5),2)) if v in edge] for v in range(5)]
def solve(scores,remove=-1):
    M=[];obs=[]
    for a,packet in enumerate(scores):
        if a==remove:continue
        for k,value in zip(packet['ids'],packet['scores']):
            row=np.zeros(9+len(scores))
            if k:row[k-1]=1.
            row[9+a]=1.
            M.append(row); obs.append(value)
    M=np.array(M)
    if remove>=0:M=np.delete(M,9+remove,axis=1)
    ans,_,rank,_=np.linalg.lstsq(M,obs,rcond=None)
    assert rank==M.shape[1]
    return float(np.linalg.norm(M@ans-obs)**2),np.r_[0.,ans[:9]]
def pick(scores):
    return sorted(sorted(range(len(scores)),key=lambda i:(-round(float(scores[i]),9),i))[:2])
def label_feasible(packets,tol,drop):
    # A constraint x_j - x_i <= c has an arc from i to j of weight c.
    d=np.full((10,10),np.inf)
    np.fill_diagonal(d,0.)
    for i,p in enumerate(packets):
        if i==drop:continue
        z=np.array(p['scores'],float)
        ix=np.ix_(p['ids'],p['ids'])
        d[ix]=np.minimum(d[ix],z[None,:]-z[:,None]+tol)
    for v in range(10):
        d=np.minimum(d,d[:,[v]]+d[[v],:])
    return np.min(d.diagonal())>=-1e-8
def validate_min(packets,value,drop):
    cases=range(5) if drop else [-1]
    assert value>=0 and any(label_feasible(packets,value+1e-8,d) for d in cases)
    assert value<1e-6 or all(not label_feasible(packets,value-1e-6,d) for d in cases)
def gold_tally(p):
    return [z for _,z in sorted(zip((-s for s in p['scores']),p['ids']))]
def main():
    keys=np.load("results/hot-keys.npz")
    gold=keys["relevance"]
    tab=list(csv.DictReader((B/'decisions.csv').open()))
    decisions={(int(row["i"]),row["arm"]):row for row in tab}
    diag={int(row['i']):row for row in csv.DictReader((B/'diagnostics.csv').open())}
    data={}
    for f in sorted((B/'runs').glob('???.json')):
        x=load(f.relative_to(B))
        for index,q in x['items'].items():
            assert int(index) not in data
            data[int(index)]=q
    assert set(data)==set(diag)==set(range(128))
    assert len(decisions)==len(tab)==128*9
    prompt_check='--tokens' in sys.argv
    if prompt_check:
        from listwise import text
        from transformers import AutoTokenizer
        raw=P("private/hot.json").read_bytes()
        assert hashlib.sha256(raw).hexdigest()==x["data"]
        inputs=json.loads(raw)
        tk=AutoTokenizer.from_pretrained(P(os.environ.get("DISTRICT_Q05","../field/models/Q05")),local_files_only=True)
    count=0
    for i,Q in data.items():
        u=Q['initial'];w=Q['shift'];a=Q['direct'];h=Q['half'];win=Q['window']
        assert [p['ids'] for p in u]==S
        assert [p['ids'] for p in w]==[s[2:]+s[:2] for s in S]
        assert a[0]['ids']==list(range(10))
        assert h[0]['ids']==[(i+5)%10 for i in range(10)]
        for packets in Q.values():
            for p in packets:
                count+=1
                if prompt_check:
                    ids=tk.apply_chat_template(text(*inputs[i],p['ids']),tokenize=True,add_generation_prompt=True)
                    assert len(ids)==p["nt"] and p["out"]==1
                    assert hashlib.sha256(np.asarray(ids,dtype="<i8").tobytes()).hexdigest()==p['sha256']
        chk=diag[i]
        for packets,k,rm in [(u,'eps0',False),(u,'eps1',True),(w,'eps1shift',True)]:
            validate_min(packets,float(chk[k]),rm)
        rounded=[dict(ids=p['ids'],scores=[round(128*score)/128 for score in p['scores']]) for p in u]
        validate_min(rounded,float(chk['eps1code']),True)
        assert sum(gold_tally(p)[0]!=gold_tally(q)[0] for p,q in zip(u,w))==int(chk['local_flips'])
        order=list(range(10))
        for j,p in zip((6,4,2,0),win):
            assert p['ids']==order[j:j+4]
            order[j:j+4]=gold_tally(p)
        ballot=np.zeros(10);borda=np.zeros(10)
        for p in u:
            ids=gold_tally(p);ballot[ids[0]]+=1
            for j,z in enumerate(ids):borda[z]+=3-j
        fits=[solve(u,r) for r in range(5)]
        tr=fits[np.argmin([v for v,_ in fits])][1]
        arms={'gbp':(u,pick(solve(u)[1])),'trim':(u,pick(tr)),
              'swap':(w,pick(solve(w)[1])),'both':(u+w,pick(solve(u+w)[1])),
              'plurality':(u,pick(ballot)),'borda':(u,pick(borda)),
              'direct':(a,pick(solve(a)[1])),'rot':(a+h,pick(solve(a+h)[1])),
              'window':(win,sorted(order[:2]))}
        assert (arms['gbp'][1]!=arms['swap'][1])==bool(int(chk['gbp_flip']))
        assert (arms['direct'][1]!=pick(solve(h)[1]))==bool(int(chk['ten_flip']))
        for name,(seq,pred) in arms.items():
            row=decisions[i,name]
            assert pred==[int(row['j']),int(row['k'])],(i,name,pred,row)
            assert int(gold[i,pred].sum())==int(row['hits'])
            assert int(row['both'])==(int(row['hits'])==2)
            assert len(seq)==int(row['calls'])==int(row['output'])
            assert sum(v['nt'] for v in seq)==int(row['input'])==int(row['tokens'])-len(seq)
            assert sum(len(v['ids']) for v in seq)==int(row['items'])
            assert sum(v['ns'] for v in seq)==int(row['ns'])
    assert count==2048
    report=load('report.json')
    assert len(report['arms'])==9
    for name,z in report['arms'].items():
        subset=[r for r in tab if r['arm']==name]
        assert len(subset)==128
        assert sum(int(r['both']) for r in subset)==z['complete']
        assert z['complete']*100/128==z['both']
        assert sum(int(r['hits']) for r in subset)*50/128==z['recall']
        assert sum(int(r['tokens']) for r in subset)/128==z['token_mean']
        assert np.isclose(sum(int(r['ns']) for r in subset)/128/1e9,z['mean_s'])
    print('PASS',len(data),'items',len(tab),'rankings',count,'LM calls; prompt hashes and input lengths checked:',prompt_check)
if __name__=='__main__':main()
