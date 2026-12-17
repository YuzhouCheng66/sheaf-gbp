from stage import read,ok,key,sha,unique,save,root
import json
rows=sorted((r for r in read('validation-00000-of-00001') if ok(r)),key=lambda r:(sha('f17_1263/'+key(r)),sha('f17_1263/'+r['id'])))
used=set()
for n in [352,640,512]:
    used.update(key(r) for r in [r for r in rows if key(r) not in used][:n])
assert len(used)==1504
later=list(unique(rows,set(used)))
assert len(later)>=3072+2600
for name,j in [('test',0),('confirm',1536)]:
    ids=[json.loads(line)['uid'] for line in open(root/(name+'key.jsonl'))]
    assert ids==[sha(key(r)) for r in later[j:j+1536]]
hashes=save('target',later[3072:3072+2600])
assert len(set(hashes))==2600
print('PASS disjoint target',len(later),flush=True)
