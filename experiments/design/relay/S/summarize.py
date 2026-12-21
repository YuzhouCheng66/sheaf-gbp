"""Print main comparisons directly from small aggregate output tables. No raw data or training."""
from pathlib import Path
from statistics import mean
import csv
R=Path(__file__).resolve().parent/'results/shift'
def table(name):
    with (R/('loom2-'+name+'.csv')).open() as f:return list(csv.DictReader(f))
def avg(rows,col):return mean(float(r[col])for r in rows)
def report1():
    print('Images, fitted minimum, test minimum, test uniform minimum, confidence floor, fixed MSE, preview MSE, predicted and observed match, coupling minimum vs 65')
    for i in '0123':
        q=table('law'+i)
        def ratio(name):
            v=[r for r in q if r['policy']==name]
            assert len(v)==64
            return min((float(r['base'])-float(r['static']))/(float(r['base'])-float(r['best']))for r in v)
        a=next(r for r in table('cost'+i) if r['policy']=='endpoints')
        v=table('break'+i)
        pred=next(r['b']for r in v if float(r['train'])<=0)
        cross=next(r['b']for r in v if float(r['avg'])<=0)
        assert pred==a['estimated'] and cross==a['cross']
        assert float(v[int(cross)-64]['hi'])<0<float(v[int(cross)-65]['lo'])
        floor=next(r['worst']for r in table('couple'+i) if r['b']=='65')
        print(a['kind'],*[round(v,8)for v in (float(q[0]['alpha']),ratio('robust'),ratio('uniform'),min(float(r['ratio'])for r in table('conf'+i)),float(a['static']),float(a['early']))],pred,cross,floor)
def report2():
    sets=[table('receiver0'),table('flag0')]
    def at(V,name,k):
        v=[r for r in V if r['rule']==name and int(r['k'])==min(k,int(r['d']))]
        assert len(v)==30
        return v
    print('Views, worst ratio over common requests and MSE averaged within each task')
    for V,names in zip(sets,[['known','matched','robust','aligned','uniform'],['reversed','pooled','pooled_copy','uniform_copy']]):
        def gain(name,k):
            v=at(V,name,k)
            return avg(v,'base')-avg(v,'mse' if V is sets[0] else 'risk')
        for key in names:
            pairs={(r['src'],r['tgt'])for r in V}
            loss=mean(avg([r for r in V if r['rule']==key and (r['src'],r['tgt'])==pair],'mse' if V is sets[0] else 'risk')for pair in pairs)
            print(key,round(min(gain(key,k)/gain('known',k)for k in range(1,17)),6),round(loss,7))
    print('Pilot and block checks')
    print([(r['block'],float(r['lower']))for r in table('orient')if r['d']=='16' and float(r['noise'])==4])
    print([(r['n'],float(r['reveal']))for r in table('estimate')if r['d']=='16'])
    print('Fresh and reused contrasts (preview benefit)')
    for r in table('effect'):
        if r['field']=='late' and (r['train']=='512' or r['kind'] in ('prompt','tau')):
            print(*(r[k]for k in ('kind','delta','lo','hi')))
if __name__=='__main__':
    report1()
    report2()
if __name__=='__main__':
    print('Relay, separate pairs and shared vectors at widths 2, 3 and 10')
    for i in range(6):
        z=[r for r in table('charge'+str(i))if r['order']=='aligned']
        print(i,round(float(z[0]['directed']),6),*[round(float(r['shared']),6)for r in z if r['b'] in ('2','3','10')])
