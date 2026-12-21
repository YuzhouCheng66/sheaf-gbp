"""Check all load-region certificates without SciPy or floating point LPs."""
from collections import defaultdict
from fractions import Fraction as F
from statistics import median

from check_followups import check
from peak import certify


def inspect():
    graphs = check('cuts')['cuts']
    plans = check('peak')['peak']
    assert len(graphs) == len(plans) == 117
    tables = defaultdict(list)
    for i, (graph, plan) in enumerate(zip(graphs, plans, strict=True)):
        loads = [F(18)]
        for key in ('dense', 'shared', 'coded'):
            certify(graph, key, plan[key])
            loads.append(F(plan[key]['peak']))
        assert all(a >= b > 0 for a, b in zip(loads, loads[1:]))
        for group in (graph['case'], 'all'):
            tables[group].append(loads)
        if i < 9 or loads[2] != loads[3]:
            print('graph', i, graph['case'], *loads)
    for key, table in tables.items():
        print(key, len(table), 'vs single, dense, shared')
        for k in range(3):
            saving = [1 - row[3] / row[k] for row in table]
            print(sum(s > 0 for s in saving), 'wins, median, max (%)',
                  *(round(float(100 * f(saving)), 5) for f in (median, max)))
        print('median peaks', *map(median, zip(*table)))


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Enable assertions')
    inspect()
