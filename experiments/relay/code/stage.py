"""Pinned extraction. The numerical experiment never sees keys during test prediction."""
import hashlib, json, random, re
from pathlib import Path
import pyarrow.parquet as pq
root=Path('private')
def sha(s):return hashlib.sha256(s.encode()).hexdigest()
def norm(t):return ' '.join(re.findall('[a-z0-9]+',t.lower()))
def key(r):return norm(r['question'])
def ok(r):
    c=r['context']
    return len(c['title'])==len(c['sentences'])==10 and all(s and ''.join(s).strip() for s in c['sentences'])
def unique(seq,excluded):
    for r in seq:
        a=key(r)
        if a in excluded:continue
        excluded.add(a)
        if len(set(r['supporting_facts']['title']))!=2 or len(set(r['context']['title']))!=10:continue
        if not set(r['supporting_facts']['title']).issubset(set(r['context']['title'])):continue
        yield r
def save(split,rows):
    stamps=[]
    with (root/(split+'.jsonl')).open('w') as f,(root/(split+'key.jsonl')).open('w') as g:
        for r in rows:
            idx=list(range(10)); random.Random(sha('f17_1263/'+r['id'])).shuffle(idx)
            c=r['context']
            docs=[[c['title'][i],''.join(c['sentences'][i])] for i in idx]
            gold=[i for i,(a,b) in enumerate(docs) if a in r['supporting_facts']['title']]
            assert len(gold)==2
            uid=sha(key(r));stamps.append(uid)
            print(json.dumps(dict(q=r['question'],docs=docs),ensure_ascii=False),file=f)
            print(json.dumps(dict(a=r['answer'],gold=gold,kind=r['type'],uid=uid)),file=g)
    print(split,len(rows),sha(''.join(stamps)),flush=True)
    return stamps
def read(split):
    hashes={'train-00000-of-00002':'76d3bb3048a7cc73c1958107c0c5872a00d7e7d00c105b81e92f6769e7822e68','train-00001-of-00002':'713661628434fbb19fff7392e2e321e4ed107e3c7c7784d0690946e5f722763f','validation-00000-of-00001':'c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6'}
    p=root/(split+'.parquet')
    assert hashlib.sha256(p.read_bytes()).hexdigest()==hashes[split]
    for b in pq.ParquetFile(p).iter_batches(500):
        yield from b.to_pylist()
def main():
    full=list(read('validation-00000-of-00001'))
    val={key(r) for r in full}
    data=sorted((r for r in full if ok(r)),key=lambda r:(sha('f17_1263/'+key(r)),sha('f17_1263/'+r['id'])))
    assert len(data)==7345
    earlier=set()
    for step in [352,640,512]:
        rest=[r for r in data if key(r) not in earlier]
        earlier.update(key(r) for r in rest[:step])
    assert len(earlier)==1504
    groups=list(unique(data,set(earlier)))
    indices=save('test',groups[:1536])+save('confirm',groups[1536:3072])
    prior=save('prior',rest[:512])
    assert len(groups)>=3072
    chosen=[]
    for part in ['train-00000-of-00002','train-00001-of-00002']:
        for i,r in enumerate(read(part)):
            if ok(r) and key(r) not in val:chosen.append((sha('relay1/'+key(r)),part,i,key(r)))
    seen=set();refs=[]
    for h,p,i,k in sorted(chosen):
        if k not in seen:refs.append((h,p,i));seen.add(k)
        if len(refs)>=21800:break
    order={(p,i):h for h,p,i in refs}
    records={}
    for part in ['train-00000-of-00002','train-00001-of-00002']:
        for i,r in enumerate(read(part)):
            if (part,i) in order:records[order[part,i]]=r
    clean=list(unique((records[h] for h in sorted(records)),set()))
    assert len(clean)>=21500
    train=save('train',clean[:20000])+save('dev',clean[20000:21500])
    assert len(set(train+indices+prior))==21500+3072+512
    print('PASS disjoint normalized questions')
if __name__=='__main__':main()
