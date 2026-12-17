"""Dataset staging; only derived numeric arrays are distributed."""
from pathlib import Path as P
import sys, re, csv, json, random, hashlib, zipfile, io, math, time
from collections import Counter,defaultdict
import numpy as np

def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()

def words(s):
    return re.findall('[a-z0-9]+',s.lower())

def save(tag,queries,marks,stats):
    out=P('private',tag+'.json')
    out.write_text(json.dumps(queries,separators=(',',':'),ensure_ascii=False))
    np.savez_compressed('results/'+tag+'-keys.npz',**{k:np.asarray(v) for k,v in marks.items()})
    print(tag,len(queries),sha(out.read_text()),stats,flush=True)

def beir(ds):
    z=zipfile.ZipFile('private/'+ds+'.zip')
    read=lambda name:z.open(ds+'/'+name)
    corpus={r['_id']:r['title']+' '+r['text'] for r in map(json.loads,read('corpus.jsonl'))}
    text={r['_id']:r['text'] for r in map(json.loads,read('queries.jsonl'))}
    rel=defaultdict(dict)
    for r in csv.DictReader(io.TextIOWrapper(read('qrels/test.tsv')),delimiter='\t'):
        rel[r['query-id']][r['corpus-id']]=float(r['score'])
    ids=sorted(corpus)
    postings=defaultdict(list)
    lens=[]
    for i,k in enumerate(ids):
        t=words(corpus[k]);lens.append(len(t))
        for w,f in Counter(t).items():
            postings[w].append((i,f))
    lens=np.asarray(lens);N=len(ids);norm=1.2*(.25+.75*lens/lens.mean())
    queries=[];marks=defaultdict(list);ticks=[]
    for qid in sorted(rel):
        tick=time.perf_counter_ns()
        s=np.zeros(N)
        for w in sorted(set(words(text[qid]))):
            pf=postings.get(w)
            if not pf:continue
            j,f=np.asarray(pf).T
            s[j]+=math.log((N+1)/(len(pf)+.5))*(2.2*f)/(f+norm[j])
        idx=np.argsort(-s,kind='stable')[:25].tolist()
        ticks.append(time.perf_counter_ns()-tick)
        random.Random(sha('layout-v1/'+qid)).shuffle(idx)
        queries.append([text[qid],[corpus[ids[i]] for i in idx]])
        marks['relevance'].append([rel[qid].get(ids[i],0.) for i in idx])
        marks['ideal'].append((sorted(rel[qid].values(),reverse=True)+[0]*10)[:10])
        marks['lex'].append(s[idx])
        marks['tie'].append(idx)
        marks['uid'].append(sha(qid))
    assert len(queries)=={'scifact':300,'nfcorpus':323}[ds]
    save(ds,queries,marks,dict(corpus=N))
    np.save('results/'+ds+'-lex-ns.npy',np.asarray(ticks))

def hot():
    import pyarrow.parquet as pq
    path=P('private/hp.validation.parquet')
    if not path.exists():path=P('../field/data_raw/hp.validation.parquet')
    assert hashlib.sha256(path.read_bytes()).hexdigest()=='c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6'
    rows=pq.read_table(path).to_pylist()
    rank=lambda s:sha('f17_1263/'+s)
    norm=lambda r:' '.join(words(r['question']))
    pool=[r for r in rows if len(r['context']['title'])==len(r['context']['sentences'])==10 and all(s and ''.join(s).strip() for s in r['context']['sentences'])]
    pool.sort(key=lambda r:(rank(norm(r)),rank(r['id'])))
    assert len(pool)==7345
    old={norm(r) for r in pool[:352]}
    rest=[r for r in pool if norm(r) not in old]
    old.update(norm(r) for r in rest[:640])
    new=[r for r in rest if norm(r) not in old];n=512
    while norm(new[n])==norm(new[n-1]):n+=1
    queries=[];marks=defaultdict(list)
    for r in new[:n]:
        c=r['context'];idx=list(range(10))
        random.Random(rank(r['id'])).shuffle(idx)
        titles=[c['title'][i] for i in idx]
        docs=[c['title'][i]+' : '+''.join(c['sentences'][i]) for i in idx]
        queries.append([r['question'],docs])
        gold=set(r['supporting_facts']['title'])
        assert len(gold)==2 and sum(s in gold for s in titles)==2
        marks['relevance'].append([int(s in gold) for s in titles])
        marks['lex'].append([len(set(words(r['question']))&set(words(d))) for d in docs])
        marks['tie'].append(list(range(10)))
        marks['uid'].append(sha(norm(r)))
    save('hot',queries,marks,dict(groups=len(set(marks['uid'])),excluded=len(old)))
if __name__=='__main__':
    for ds in ['scifact','nfcorpus']:beir(ds)
    hot()
