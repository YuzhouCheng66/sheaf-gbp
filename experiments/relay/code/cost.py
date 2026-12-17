"""Offline accounting. A sum of measured stage times omits orchestration and Beam latency."""
from route import P,write
import csv,itertools,json
import numpy as np
def data(path):
    with open(P/path) as f:return list(csv.DictReader(f))
def reader(folder):
    rows=data(folder+'/rows.csv')
    n=384
    records={}
    for r in rows:
        records.setdefault(r['policy'],{})[int(r['i'])]=r
    return {k:[t[i] for i in range(n)] for k,t in records.items()}
def panel(s,folder):
    n=384
    ra=reader(folder)
    first={}
    for name in ['plain','rule','doc','pair','full','edge','cover','tilt','graph','neural']:
        path=s+'-'+name+'.csv'
        if not (P/path).exists():continue
        for r in data(path):
            p=r['policy'];i=int(r['i'])
            if i<n:first.setdefault(p,{})[i]=r
    first['bm25']=first['bmfast']
    for r in data(s+'-decisions.csv'):
        if r['policy']!='full' or int(r['i'])>=n:continue
        p='gate'+str(round(1000*float(r['eps'])))
        i=int(r['i'])
        if p not in ra:continue
        e=1-int(r['local'])
        assert ra[p][i]['prompt']==ra['beam_archive' if e else 'full'][i]['prompt']
        assert int(r['hybrid'])==int(int(ra[p][i]['hits'])==2)
        first.setdefault(p,{})[i]=dict(ns=r['local_ns'],tokens=0,e=e)
    rows=[]
    fields={};g=np.random.default_rng(12041)
    w=g.multinomial(n,np.full(n,1/n),size=5000)/n
    def pair(x,scale=1):return np.quantile(w@x,[.025,.975])*scale
    for p,v in sorted(ra.items()):
        arr=lambda name:np.asarray([float(r[name]) for r in v])
        em=arr('em'); f=arr('f1')
        t=arr('ns')/1e6; tokens=arr('input')+arr('output')
        if p in first:
            a=[first[p][i] for i in range(n)]
            c=np.array([int(z['ns']) for z in a])/1e6
            x=np.array([int(z.get('e',0)) for z in a])
            k=np.array([int(z['tokens']) for z in a])
        else:
            assert p in ['beam_archive','closed','all10','oracle']
            c=k=np.zeros(n)
            x=np.full(n,int(p=='beam_archive'))
        fields[p]=dict(em=em,f1=f,reader=t,partial=t+c,tokens=tokens,expert=x)
        d=dict(panel=folder,policy=p,n=n,exact=int(em.sum()),em=em.mean(),f1=f.mean(),
               tokens=tokens.mean(),selector_tokens=k.mean(),selector_ms=c.mean(),reader_ms=t.mean(),
               known_ms=(t+c).mean(),expert_queries=x.sum(),full_pair=int((arr('hits')==2).sum()))
        rows.append(d)
        if p in ['full','bge','gate5','all10','beam_archive','gaussian','doc','bm25','tilt','ppr']:
            print(folder,p,d['exact'],round(d['f1'],4),round(d['known_ms'],2),round(d['tokens'],2),d['expert_queries'])
    contrasts=[]
    for other,a in fields.items():
        if other=='full':continue
        rec=dict(panel=folder,reference=other)
        for key,b in a.items():
            diff=fields['full'][key]-b
            lo,hi=pair(diff)
            rec.update({key:diff.mean(),key+'_lo':lo,key+'_hi':hi})
        contrasts.append(rec)
    write(folder+'-cost.csv',rows)
    write(folder+'-costdiff.csv',contrasts)
    return fields
def allpanels():
    for s,folder in [('test','qa'),('confirm','qa-confirm')]:
        q=panel(s,folder)
        if (P/('last-'+s) / 'rows.csv').exists():
            q2=panel(s,'last-'+s)
            rows=[]
            n=384
            w=np.random.default_rng(4209).multinomial(n,np.full(n,1/n),size=5000)/n
            for metric in ['em','f1','partial','tokens']:
                a=q['full'][metric]-q['all10'][metric]; b=q2['full'][metric]-q2['all10'][metric]
                for comparison,y in [('first',a),('last',b),('last_minus_first',b-a),('local_order',q2['full'][metric]-q['full'][metric]),
                                     ('all_order',q2['all10'][metric]-q['all10'][metric])]:
                    lo,hi=np.percentile(w@y,[2.5,97.5])
                    rows.append(dict(split=s,metric=metric,comparison=comparison,delta=y.mean(),lo=lo,hi=hi))
            write(s+'-order.csv',rows)
    if (P/'qa-cpu'/'rows.csv').exists():panel('test','qa-cpu')
if __name__=='__main__':allpanels()
