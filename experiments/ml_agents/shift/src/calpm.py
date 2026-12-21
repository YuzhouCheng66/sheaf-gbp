"""PMF with the LM mean correction and its two-channel version, frozen forms."""
from pulseexpert import pmf
from pulsefixed import *
import loomcore as lo
from functools import lru_cache

@lru_cache(None)
def ipip():
    return lo.panel(), lo.panel('eval')[0], lo.planmap()

def setup(tag, b, n):
    if tag == 'ip':
        (tr, _, mask, key), te, forms = ipip()
        C, I = np.flatnonzero(mask[b]), np.flatnonzero(~mask[b])
        h = dict(key=key, C=C, T=I, I=I, d=1, k=40)
        return lo.bits(tr[b, :n]), h, lo.bits(te[b]), forms[b]
    Y, h = query(tag, b, n)
    A = np.fromstring(plans()[tag, b, n]['queries'], sep=' ', dtype=int)
    return Y, h, test(tag, b), A

def calibration(Y, J, I, key, mode, B, t):
    def predict(x):
        return (x @ B + t).clip(0, 1)
    if mode == 'none':
        return predict, 0
    # Conceptually each column of R is a target direction. V @ R / denom
    # gives the group means, with disjoint columns for the two-group fit.
    if mode == 'both':
        L = np.stack([key[J], np.ones(len(J))], 1)
        R = np.stack([key[I] > 0, key[I] < 0], 1).astype(float)
    elif mode == 'key':
        L, R = key[J, None], key[I, None]
    else:
        assert mode == 'mean'
        L, R = np.ones((len(J), 1)), np.ones((len(I), 1))
    denom = np.sum(R*R, 0)
    assert (denom > 0).all()
    f = (Y[:, J] - .5) @ L / len(J)
    g = (Y[:, I] - .5) @ R / denom
    F = f-f.mean(0)
    if L.shape[1] == 1:
        W = F.T @ g / max(float((F.T @ F).item()), 1.e-14)
    else:
        W = np.linalg.lstsq(F, g-g.mean(0), rcond=1.e-10)[0]
    a = g.mean(0)-f.mean(0) @ W
    def corrected(x):
        pred = predict(x)
        goal = (((x-.5) @ L / len(J)) @ W + a).clip(-.5, .5)
        residual = goal - (pred-.5) @ R / denom
        return (pred + residual @ R.T).clip(0, 1)
    return corrected, W.nbytes+a.nbytes

def evaluate(tag, b, n):
    Y, h, Z, A = setup(tag, b, n)
    I = h['I']
    assert len(Y) == 64 and len(Z) == 128 and len(A) == h['k']
    M, ft = measure(lambda:pmf(Y, h, b))
    if tag == 'ip':
        Q, dt = measure(lambda:lo.design(M, h['C'], I, h['k']), 3)
    else:
        Q, dt = measure(lambda:select(M, h), 3)
    rows = []
    for pol, S in [('own', Q), ('same', A)]:
        J = ids(S, h['d'])
        assert len(set(J)) == len(J) and not set(J).intersection(I)
        (B, t), pt = measure(lambda:affine(M, h, S), 3)
        x = np.ascontiguousarray(Z[:, J])
        for kind in ('none', 'key', 'mean', 'both'):
            (fn, extra), ct = measure(lambda:calibration(Y, J, I, h['key'], kind, B, t), 3)
            y, bt = measure(lambda:fn(x), 11)
            u, st = measure(lambda:fn(x[:1]), 31)
            assert y.shape == (128,len(I)) and 0 <= y.min() <= y.max() <= 1
            assert abs(y[:1]-u).max() < 1.e-7
            rows.append(dict(tag=tag,rep=b,n=n,method=kind,policy=pol,queries=strq(S),
                bits=len(J),cache=B.nbytes+t.nbytes+extra,brier=float(loss(Z[:, I],y)),
                fit_s=ft+pt+ct+(dt if pol=='own' else 0.),single_s=st,batch_s=bt))
    return rows

if __name__ == '__main__':
    try:
        work = [('ip', b, 64) for b in range(64)] + tasks()
        part = [u for j, args in enumerate(work) if j%c.size==c.rank for u in evaluate(*args)]
        result = c.gather(part, root=0)
        if c.rank == 0:
            rows = sum(result, [])
            assert len(rows)==205*8
            with (R/'cal-pmf.csv').open('x') as f:
                w=csv.DictWriter(f,fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
            print('blocks', len(work), 'stored', len(rows))
    except BaseException:
        traceback.print_exc()
        c.Abort(1)
