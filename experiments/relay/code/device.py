"""Paired CPU versus accelerator checks on common inputs. No hardware isolation."""
from route import P,write
import numpy as np
import csv
def enc():
    rows=[]
    for model in ['mini','bge']:
        base=np.load(P/('test-'+model+'-0.npz'))
        sub=[np.load(P/('cpu/test-'+model+'-'+str(j)+'.npz')) for j in range(8)]
        cpu={k:np.concatenate([s[k] for s in sub]) for k in sub[0].files}
        ix=cpu['i'];assert len(ix)==len(set(ix))==384 and np.all(ix%32<8)
        assert np.array_equal(base['k'][ix],cpu['k'])
        out=[]
        for name,z in [('gpu',{k:base[k][ix] for k in base.files}),('cpu',cpu)]:
            out.append(np.sort(np.argsort(-z['x'],axis=1,kind='stable')[:,:2],axis=1))
        rows.append(dict(model=model,n=len(ix),ms_cpu=cpu['ns'].mean()/1e6,ms_gpu=base['ns'][ix].mean()/1e6,
                 max_delta=abs(base['x'][ix]-cpu['x']).max(),changed=(out[0]!=out[1]).any(1).sum(),
                 expanded_changed=(np.sort(cpu['pair'],1)!=np.sort(base['pair'][ix],1)).any(1).sum()))
    print(rows)
    write('device-encoder.csv',rows)
def qa():
    def load(folder):
        return {(r['policy'],int(r['i'])):r for r in csv.DictReader(open(P/folder/'rows.csv'))}
    a=load('qa');b=load('qa-cpu')
    assert b.keys()<=a.keys()
    rows=[]
    for name in sorted(set(k for k,i in b)):
        qa=[(a[name,i],b[name,i]) for i in range(384)]
        assert all(x['prompt']==y['prompt'] for x,y in qa)
        em=lambda v:np.array([int(k[v]['em']) for k in qa])
        ms=lambda v:np.mean([int(k[v]['ns']) for k in qa])/1e6
        rows.append(dict(policy=name,n=384,em_gpu=em(0).sum(),em_cpu=em(1).sum(),
              changes=(em(0)!=em(1)).sum(),reader_gpu=ms(0),reader_cpu=ms(1)))
    write('device-reader.csv',rows)
if __name__=='__main__':
    enc()
    if (P/'qa-cpu'/'rows.csv').exists():qa()
