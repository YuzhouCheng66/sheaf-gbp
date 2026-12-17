"""Cross-check saved costs, paired outcomes, timing summaries and counterfactuals."""
import os,numpy as np,csv,sys,json
from pathlib import Path
from collections import defaultdict
import tempfile,subprocess,shutil
def read(p):
    with open(p) as f:return list(csv.DictReader(f))
def check_file(a,b):
    u,v=read(a),read(b)
    assert len(u)==len(v)>0
    for x,y in zip(u,v):
        assert x.keys()==y.keys()
        for k in x:
            if x[k]!=y[k]:
                assert abs(float(x[k])-float(y[k]))<1e-7,(b,k,x[k],y[k])
    print('PASS',b,len(v))
def main():
    root=Path.cwd()
    with tempfile.TemporaryDirectory() as d:
        z=Path(d)
        for p in ['code','tests','results']:
            shutil.copytree(root/p,z/p)
        env=dict(os.environ,PYTHONPATH=str(z/'code')+os.pathsep+os.environ.get('PYTHONPATH',''))
        for script in [['code/report.py','live','gpu','panel'],['tests/shift.py'],['tests/overload.py']]:
            subprocess.run([sys.executable,'-B',*script],cwd=z,env=env,check=True,stdout=subprocess.DEVNULL)
        for p in ['means','against','live','livepaired','gpu','gpupaired','drift','twins','overload']:
            check_file(z/'results'/(p+'.csv'),root/'results'/(p+'.csv'))
    for prefix in ['bound','net','scale']:
        table=defaultdict(list)
        for r in read('results/'+prefix+'_rows.csv'):
            table[r['q'],r['t'],r['solver']].append(r)
        summaries=read('results/'+('scaling' if prefix=='scale' else prefix)+'.csv')
        for r in summaries:
            a=table.pop((r['q'],r['t'],r['solver']))
            assert len(a)==int(r['n'])
            v=[float(x['ms']) for x in a]
            assert min(v)>0 and np.allclose([np.median(v),np.quantile(v,.95),np.mean(v)],[float(r[k]) for k in ['med_ms','p95_ms','mean_ms']])
            if prefix!='scale':
                assert all(int(x['ok'])==int(r['solver'] not in ['matrix','fast','plain']) for x in a)
        assert not table
        print('PASS',prefix,len(summaries))
    for row in ['third','follow']:
        base=Path('audio')/row; sums=read(base/'stats.csv')
        data=defaultdict(list)
        for r in read(base/'perclip.csv'):data[r['env'],r['fault'],r['policy']].append(r)
        for r in sums:
            arr=data.pop((r['env'],r['fault'],r['policy']))
            assert len(arr)==300 and len(set(x['clip'] for x in arr))==300
            for key in ['pass','osc','ms','calls','bytes','waves','slots']:
                if key in r and key in arr[0]:
                    assert abs(np.mean([float(x[key]) for x in arr])-float(r[key]))<1.e-7
        assert not data
        print('PASS clip summaries',row,len(sums))
    mixed=read('results/drift.csv')
    print('Device drift',len(mixed),sum(int(x['errors']) for x in mixed),'changed inputs',sum(int(x['errors'])>0 for x in mixed),'changed decisions',sum(int(x['keep'])==0 for x in mixed))
if __name__=='__main__':main()
