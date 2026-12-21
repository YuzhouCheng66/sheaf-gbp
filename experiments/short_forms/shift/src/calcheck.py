"""Paired differences and timing summaries for the exploratory PMF extension."""
from roomcheck import *

def main():
    site={(z['tag'],int(z['rep'])):z['site'] for z in read('pulse-panel')}
    old={(z['tag'],int(z['rep']),z['policy']):z for z in read('pulse-expert') if z['method']=='pmf'}
    ref={(z['tag'],int(z['rep']),int(z['k'])):(z['queries'],float(z['brier'])) for z in read('pulse-sc')
         if z['method']=='split' and int(z['n'])==64}
    ref.update({('ip',int(z['rep']),int(z['k'])):(z['queries'],float(z['loss'])) for z in read('loom-score')
                if z['task']=='bin' and z['method']==z['policy']=='split'})
    assert len(ref)==269 and len(old)==282
    data=read('cal-pmf')
    assert len(data)==1640
    summaries=[];pairs=[]
    for tag,N,nunits,k,d in [('ip',64,64,40,1),('st',73,10,4,8),('en',68,25,3,4)]:
        for pol in ('own','same'):
            for m in ('none','key','mean','both'):
                rows=[z for z in data if (z['tag'],z['policy'],z['method'])==(tag,pol,m)]
                assert len(rows)==N and {int(z['rep']) for z in rows}==set(range(N))
                units=defaultdict(list)
                for z in rows:
                    b=int(z['rep'])
                    assert int(z['bits'])==k*d and len(set(z['queries'].split()))==k
                    assert int(z['n'])==64 and 0 <= float(z['brier']) <= 1
                    if pol=='same':assert z['queries']==ref[tag,b,k][0]
                    if tag!='ip' and m=='none':
                        assert z['queries']==old[tag,b,pol]['queries']
                        check(z['brier'], old[tag,b,pol]['brier'])
                    assert z['queries']==next(q['queries'] for q in data if
                          (q['tag'],q['rep'],q['policy'],q['method'])==(tag,z['rep'],pol,'none'))
                    units[b if tag=='ip' else site[tag,b]].append(z)
                assert len(units)==nunits
                head=dict(tag=tag,policy=pol,method=m,blocks=N,units=nunits)
                def grouped(f):
                    return [st.mean(f(z) for z in U) for U in units.values()]
                summaries.append(dict(**head,brier=st.mean(grouped(lambda z:float(z['brier']))),
                                 **{u:st.median(float(z[u]) for z in rows)
                                    for u in ['bits','cache','fit_s','single_s','batch_s']}))
                for j in ([40,36] if tag=='ip' else [k]):
                    rr=lambda z:ref[tag,int(z['rep']),j][1]
                    D=grouped(lambda z:float(z['brier'])-rr(z))
                    pairs.append(dict(**head,ref_k=j,ref_brier=st.mean(grouped(rr)),**pair(D,32)))
    assert len(pairs)==32 and len(summaries)==24
    save('cal-summary',summaries)
    save('cal-pairs',pairs)
    print('paired rows',len(pairs),'positive lower bounds',sum(z['lo']>0 for z in pairs))
if __name__=='__main__':main()
