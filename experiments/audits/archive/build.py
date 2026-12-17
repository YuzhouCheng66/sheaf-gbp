"""Index only the listed prior releases. No inference, network, or outside writes."""
from pathlib import Path
from collections import Counter
from statistics import mean
import argparse, csv, hashlib, io, json, math, re

HERE = Path(__file__).resolve().parent
FILES = (HERE / 'inputs.txt').read_text().splitlines()
DATA = HERE / 'data'


def sha(b):
    return hashlib.sha256(b).hexdigest()


def rows(text, delimiter=','):
    return list(csv.DictReader(io.StringIO(text), delimiter=delimiter))


def emit(name, data):
    assert data, name
    s = io.StringIO()
    w = csv.DictWriter(s, fieldnames=list(data[0]), lineterminator='\n')
    w.writeheader()
    w.writerows(data)
    content = s.getvalue()
    assert not re.search(r'/Users/|/home/|/rds/|session-[a-z0-9]|@[^\s]+\.(com|edu|ac\.uk)', content), name
    (DATA / name).write_text(content, encoding='utf-8')


def snapshot(src):
    def get(file):
        return rows(src['atlas/history/'+file+'.csv'])
    for name, skip in [('ledger','links'),('sources','url'),('sections','link'),('json_index',''),
                       ('e7_paired',''),('e7',''),('e7_rounding',''),('e7_houses',''),('p5','')]:
        out = [{k:v for k,v in r.items() if k != skip} for r in get(name)]
        emit(name+'.csv',out)
    ledger = get('ledger')
    aliases = []
    for name in ['study','general']:
        key = name+'/history/ledger.csv'
        cur = {r['id']:r for r in rows(src[key])}
        for r in ledger:
            other = cur[r['id']]
            assert other['domain']==r['domain']
            diffs = [k for k in r if k!='links' and r[k]!=other.get(k)]
            aliases.append(dict(snapshot=key, id=r['id'], canonical='atlas/history/ledger.csv',
                                changed_fields=' '.join(diffs)))
        assert len(cur)==len(ledger)
    emit('reuse.csv',aliases)


def tables(src):
    # Keep exact LaTeX rows including multi-column headers instead of guessing units.
    pattern = re.compile(r'\\begin\{(tabular\*?|tabularx)\}.*?\\end\{\1\}', re.S)
    out=[]
    for file, s in src.items():
        if not file.endswith('.tex'):
            continue
        for n, m in enumerate(pattern.finditer(s),1):
            start = s.count('\n',0,m.start())+1
            raw = m.group(0)
            if file=='general/paper/mapplot.tex':
                continue  # illustrative image grid
            # The caption may stand before, after or outside the tabular.
            raw = re.sub(r'https?://[^}\s]+','[source]', raw)
            out.append(dict(source=file, table_in_file=n, line=start,
                            end_line=start+raw.count('\n'), latex=raw))
    emit('tables.csv',out)


def science(src):
    out=[]
    faults=[]
    changes=[]
    for file, text in src.items():
        if not file.startswith('field/report/'):
            continue
        block = file.split('/')[-2]
        corpus = 'QASC' if block.startswith('qs') else 'OpenBookQA'
        split = 'dev' if block.endswith('dev') else 'eval'
        panel = 'L' if '/scale/' in file else 'S'
        meta = json.loads(src[file.rsplit('/',1)[0]+'/summary.json'])
        extra = file.endswith('extension.json')
        if not extra:
            for policy,v in meta.get('active_minus',{}).items():
                changes.append(dict(corpus=corpus,panel=panel,split=split,source=file,
                                    reference=policy,changed=v['changed'],n=meta['n'],
                                    delta_accuracy=v['diff'][0],lo95=v['diff'][1],hi95=v['diff'][2],
                                    delta_tokens=v['tokens'][0],token_lo95=v['tokens'][1],token_hi95=v['tokens'][2]))
            for world,x in meta.get('stress',{}).items():
                for policy,v in x['arms'].items():
                    first = policy in ('front','front_trim')
                    dif = v['vs_gbp']['diff']
                    faults.append(dict(corpus=corpus,panel=panel,split=split,source=file,
                                       world=world,policy=policy,n_items=meta['n'],
                                       accuracy=v['accuracy'],calls=4 if first else 8,
                                       tokens=x['front_tokens' if first else 'tokens'],
                                       delta_accuracy=dif[0],lo95=dif[1],hi95=dif[2]))
        methods = json.loads(text) if extra else meta['means']
        for key, row in methods.items():
            d = row['accuracy']
            accuracy = d[0] if isinstance(d, list) else d
            n = row.get('n',meta['n'])
            assert abs(accuracy*n-round(accuracy*n))<1e-6, (file,key,n)
            if not extra:
                assert math.isclose(row['tokens'],row['input']+row['output'])
                assert 0<=row['Q15']<=row['tokens']+1e-10
            out.append(dict(corpus=corpus, panel=panel, split=split, block='extension' if extra else 'main',
                            source=file, policy=key, n=n, hits=round(accuracy*n), accuracy=accuracy,
                            calls=row['calls'], tokens=row['tokens'], input=row.get('input',''),
                            output=row.get('output',''), larger_role_tokens=row.get('Q15',''),
                            waves=row['depth' if extra else 'waves'], score_bits=row.get('bits',''),
                            panel_rows=meta['n'], panel_question_groups=meta['groups']))
    emit('science.csv',out)
    emit('stress.csv',faults)
    emit('active_minus.csv',changes)
    # Full evaluation arms only. Treat lengths, calls and waves as distinct.
    frontier=[]
    for v in out:
        if v['split']!='eval' or v['n']!=v['panel_rows']:
            continue
        def dominates(w):
            if w['split']!='eval' or w['n']!=w['panel_rows']:
                return False
            if (w['panel'],w['corpus'])!=(v['panel'],v['corpus']):
                return False
            def cost(x):
                return (-x['hits'],x['tokens'],x['calls'],x['waves'])
            a,b=cost(w),cost(v)
            return all(i<=j for i,j in zip(a,b)) and a!=b
        refs=[w['block']+'/'+w['policy'] for w in out if dominates(w)]
        frontier.append(dict(corpus=v['corpus'],panel=v['panel'],policy=v['block']+'/'+v['policy'],
                             hits=v['hits'],n=v['n'],tokens=v['tokens'],calls=v['calls'],waves=v['waves'],
                             undominated=int(not refs),dominators=' '.join(refs)))
    emit('frontier.csv',frontier)


def verify():
    def get(n):
        return rows((DATA / (n+'.csv')).read_text())
    history = get('ledger')
    assert [x['id'] for x in history]==['H%03d'%i for i in range(1,127)]
    assert len(get('reuse'))==252
    assert not any(x['changed_fields'] for x in get('reuse'))
    assert len(get('sections'))==478
    assert len(get('json_index'))==1398
    assert len([u for u in get('json_index') if u['role']=='summary'])==17
    assert len(get('e7_houses'))==576
    assert len(get('e7_rounding'))==192
    p5=get('p5')
    assert len(p5)==26 and sum(r['success']=='True' for r in p5)==9
    assert sum(int(r['contact_events']) for r in p5)==12569
    for r in get('e7_paired'):
        subset = [x for x in get('e7_houses') if (x['panel'],x['tier'])==(r['panel'],r['tier'])]
        assert set(Counter(x['house'] for x in subset).values())=={4}
        assert len(subset)==96
        other = 'net_f1' if r['reference']=='NET' else 'learned_f1'
        d = 100*mean(float(x['fixed_f1'])-float(x[other]) for x in subset)
        assert abs(d-float(r['mean_delta_pp']))<1e-8, (r,d)
    science_rows = get('science')
    matched=[r for r in get('active_minus') if r['split']=='eval' and r['reference']=='gbp']
    assert sum(int(r['n']) for r in matched)==2600 and all(int(r['changed'])==0 for r in matched)
    assert len({(r['corpus'],r['panel'],r['world']) for r in get('stress') if r['split']=='eval'})==20
    for r in get('frontier'):
        if r['policy'] in ('main/active','extension/pair'):
            assert 'extension/rot' in r['dominators'].split()
    for task,n in [('QASC',800),('OpenBookQA',500)]:
        for panel in ('S','L'):
            a={(r['block'],r['policy']):r for r in science_rows if r['split']=='eval'
                 and r['corpus']==task and r['panel']==panel}
            def row(key):
                return a['extension' if key in ('rot','pair','pair_all','rot_all') else 'main',key]
            for active,base in [('active','gbp'),('pair','pair_all'),('rot','rot_all')]:
                v,w=row(active),row(base)
                assert v['hits']==w['hits'] and int(v['n'])==int(w['n'])==n
                assert float(v['calls'])<float(w['calls']) and float(v['tokens'])<float(w['tokens'])
            assert int(row('rot')['hits'])>int(row('pair')['hits'])
            assert float(row('rot')['tokens'])<float(row('pair')['tokens'])
            assert float(row('rot')['tokens'])<float(row('active')['larger_role_tokens'])
            if task=='OpenBookQA' and panel=='S':
                fixed=a['main','order_fixed1']
                active=row('active')
                big=float(active['larger_role_tokens'])-float(fixed['larger_role_tokens'])
                small=float(fixed['tokens'])-float(active['tokens'])+big
                assert math.isclose(big,4.424) and math.isclose(small,37.630)
    families = get('families')
    manifest = get('inputs')
    assert len(families)==len(set(x['id'] for x in families))==66
    assert len(get('tables'))==53 and len(science_rows)==359
    assert all(x['evidence'] in FILES for x in families)
    assert {x['source'] for x in manifest}==set(FILES)
    assert (HERE/'families.psv').exists() and families==rows((HERE/'families.psv').read_text(),'|')
    assert all('\\begin{tabular' in r['latex'] and r['source'] in FILES for r in get('tables'))
    print('History', dict(Counter(r['domain'] for r in history)))
    print('Reuse with changes',sum(bool(r['changed_fields']) for r in get('reuse')))
    print('Narrative contrasts',len(families),'tables',len(get('tables')),'science arms',len(science_rows))
    print('PASS archive')


def build(root):
    DATA.mkdir(exist_ok=True)
    blobs={p:(root/p).read_bytes() for p in FILES}
    emit('inputs.csv', [dict(source=k,bytes=len(v),sha256=sha(v)) for k,v in blobs.items()])
    src={k:v.decode('utf-8-sig') for k,v in blobs.items()}
    snapshot(src)
    tables(src)
    science(src)
    assert json.loads(src['study/results/compare_plain_gbp.json'])['instances']==1248
    groups=rows((HERE/'families.psv').read_text(),'|')
    for row in groups:
        assert None not in row and all(row.values()), row
        assert row['evidence'] in src, row
        assert row['anchor'] in src[row['evidence']], (row['id'],row['anchor'])
    emit('families.csv',groups)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,help='Parent of atlas, study, general and field')
    args=p.parse_args()
    if args.root:
        build(args.root)
    verify()


if __name__=='__main__':
    main()
