"""Only read the public upstream tree at this exact commit. Do not execute downloaded programs."""
from pathlib import Path
import json,hashlib,urllib.request as url,zipfile,io,time,concurrent.futures
rev='fdb7ff612f6277b8deb1debf3f6813df268a8d99'
P=Path('private/jq');R=Path('results/shift');pk=P/'repo';pk.mkdir(exist_ok=True,parents=True)
def fetch(u):
    for j in range(4):
        try:
            with url.urlopen(u,timeout=65) as f:return f.read()
        except Exception as e:
            if j==3:raise
            time.sleep(2**j)
def blob(v):return hashlib.sha1(b'blob '+str(len(v)).encode()+b'\0'+v).hexdigest()
T=json.loads(fetch('https://api.github.com/repos/Chao1208/judgefolio/git/trees/'+rev+'?recursive=1'))
assert not T['truncated']
items={v['path']:v for v in T['tree'] if v['type']=='blob' and (v['path'].startswith(('code/judgefolio/','data/')) or v['path'] in ['README.md','LICENSE','code/protocol.json','code/examples/run_task.py','code/README.md','code/experiments/evaluate.py'])}
print(len(items),'blobs',sum(z['size'] for z in items.values()),'bytes')
assert sum(v['size'] for v in items.values())<90000000
def put(z):
    key,v=z
    assert '..' not in key and not key.startswith('/')
    f=pk/key;f.parent.mkdir(exist_ok=True,parents=True)
    if f.exists():raw=f.read_bytes()
    elif archive:raw=archive.read('judgefolio-'+rev+'/'+key)
    else:raw=fetch('https://raw.githubusercontent.com/Chao1208/judgefolio/'+rev+'/'+key)
    assert blob(raw)==v['sha'] and len(raw)==v['size'],key
    if not f.exists():f.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()+'  '+str(f)+'\n'
try:
    archive=zipfile.ZipFile(io.BytesIO(fetch('https://codeload.github.com/Chao1208/judgefolio/zip/'+rev)))
except Exception:archive=None
with concurrent.futures.ThreadPoolExecutor(4) as pool:lines=list(pool.map(put,sorted(items.items())))
with (R/'jq-data.sha256').open('x') as f:f.writelines(lines)
print('checked against Git blob IDs',len(lines))
