"""Exact fixed-point Gaussian parameter sums on the seven-node relay graph."""
from itertools import combinations
from math import prod
import json
import struct
from pathlib import Path
from time import perf_counter_ns
from statistics import median

EDGES = [(0, j) for j in [4, 5, 6]] + [(i, j) for i in [1, 2, 3] for j in [4, 5, 6] if i+j != 7]
HEADER = struct.Struct('!IIII')
PARENTS = [4, 4, 5]
TREE = EDGES[:3] + list(zip([1, 2, 3], PARENTS))


def side(tree, i, j):
    out = {i}
    for _ in range(7):
        for u, v in tree:
            if {u, v} != {i, j} and (u in out or v in out):
                out.update([u, v])
    return out


TREES = [t for t in combinations(EDGES, 6) if len(side(t, 0, -1)) == 7]
assert len(TREES) == 50


def width(base, B):
    return (pow(base, B)-1).bit_length()


def tree_costs(b, B):
    q = 2**b-1
    cache = {(k, j): width((1+k*q)**3 * (1+j*q)**6, B)
             for k in range(1, 7) for j in range(5)}
    out = []
    for t in TREES:
        sizes = [cache[len(s), len(s.intersection(range(4)))] for a, d in t for s in
                 (side(t, a, d), side(t, d, a))]
        out.append([sum(sizes), sum((z+7)//8 for z in sizes)])
    return out


def route(b, data, coded):
    import numpy as np
    B = len(data)
    q = (1 << b)-1
    assert data.dtype == np.int64 and data.shape == (B, 7, 9)
    assert data.min() >= 0 and data.max() <= q
    assert data[:, 4:, 3:].max() == 0
    packets = []

    def send(i, j, fields):
        assert tuple(sorted([i, j])) in EDGES
        bases, vals = [], []
        for array, low, high in fields:
            bases.extend([high-low+1]*array.shape[1])
            vals.append(array-low)
        X = np.column_stack(vals)
        assert X.shape == (B, len(bases)) and (X >= 0).all() and (X < bases).all()
        idx = 0
        for row in X.tolist():
            for digit, radix in zip(row, bases):
                idx = idx*radix + digit
        bits = width(prod(bases), B)
        pkt = HEADER.pack(i, j, B, bits) + idx.to_bytes((bits+7)//8, 'big')
        assert HEADER.unpack_from(pkt) == (i, j, B, bits)
        idx = int.from_bytes(pkt[HEADER.size:], 'big')
        decoded = []
        for _ in range(B):
            for radix in reversed(bases):
                idx, rem = divmod(idx, radix)
                decoded.append(rem)
        assert idx == 0
        Z = np.array(decoded[::-1], dtype=np.int64).reshape(X.shape)
        packets.append([i, j, bits, len(pkt)])
        fields_out = []
        start = 0
        for array, low, high in fields:
            stop = start+array.shape[1]
            fields_out.append(Z[:, start:stop]+low)
            start = stop
        return fields_out

    def natural(h, count):
        return h, 0, count*q

    h = [data[:, j, :3] for j in range(7)]
    p = [data[:, j, 3:] for j in range(4)]
    recovered_vectors = {}
    relay_h = {j: h[j].copy() for j in (4, 5, 6)}
    relay_p = {j: [] for j in (4, 5, 6)}
    # For each leaf, the first combination shares its packet with the vector.
    for i, j in enumerate(PARENTS, 1):
        if coded:
            a, d = p[i][:, ::2], p[i][:, 1::2]
            first = [(a, 0, q), (a-d, -q, q), (d-a, -q, q)][i-1]
            other, second = [(5, d), (6, d), (6, a)][i-1]
            relay_p[other].append(send(i, other, [natural(second, 1)])[0])
        else:
            first = natural(p[i], 1)
        vec, prec = send(i, j, [natural(h[i], 1), first])
        recovered_vectors[i] = vec
        relay_h[j] += vec
        relay_p[j].append(prec)
    groups, terms = {}, {}
    for j in (4, 5, 6):
        fields = [natural(relay_h[j], PARENTS.count(j)+1)]
        if coded:
            fields.append((sum(relay_p[j]), -q if j in (4, 5) else 0, 2*q))
        elif relay_p[j]:
            fields.append(natural(sum(relay_p[j]), PARENTS.count(j)))
        items = send(j, 0, fields)
        groups[j] = items[0]
        if len(items) > 1:
            terms[j] = items[1]
    total_h = h[0]+sum(groups.values())
    if coded:
        collected = np.stack([terms[4]+terms[6], terms[5]+terms[6]], axis=2).reshape(B, 6)
    else:
        collected = sum(terms.values())
    total_p = p[0]+collected
    answers = {0: np.column_stack([total_h, total_p])}
    for j in (4, 5, 6):
        deg = PARENTS.count(j)
        outside = total_p if coded or not deg else total_p-sum(relay_p[j])
        vec, prec = send(0, j, [natural(total_h-groups[j], 6-deg),
                                natural(outside, 4 if coded else 4-deg)])
        vec += relay_h[j]
        if not coded and deg:
            prec += sum(relay_p[j])
        answers[j] = np.column_stack([vec, prec])
        for i, parent in enumerate(PARENTS, 1):
            if j != parent:
                continue
            # Relay knows the child's vector. A coded relay need not know
            # the child's full precision, so the child decodes by subtraction.
            child_vec = recovered_vectors[i]
            v, w = send(j, i, [natural(vec-child_vec, 6), natural(prec % (3*q+1), 3)])
            answers[i] = np.column_stack([v+h[i], (w-p[i]) % (3*q+1)+p[i]])
    truth = data.sum(axis=1)
    assert len(answers) == 7 and all(np.array_equal(a, truth) for a in answers.values())
    return dict(trace=packets, bits=sum(p[2] for p in packets), bytes=sum(p[3] for p in packets)), answers[0]


def packets():
    import numpy as np
    rng = np.random.default_rng(349550)
    out = []
    for b in (8, 12, 16, 20, 24):
        for B in (1, 8, 32, 128):
            costs = tree_costs(b, B)
            data = rng.integers(1 << b, size=(B, 7, 9), dtype=np.int64)
            data[:, 4:, 3:] = 0
            extremal = data.copy()
            results = {}
            for method in ('tree', 'code'):
                coded = method == 'code'
                for z in (0, 1, 2, 3):
                    extremal.fill(0)
                    if z == 1:
                        extremal.fill(2**b-1)
                    elif z:
                        extremal[:, :, z%2::2] = 2**b-1
                    extremal[:, 4:, 3:] = 0
                    route(b, extremal, coded)
                times = []
                for _ in range(9):
                    now = perf_counter_ns()
                    rec, _ = route(b, data, coded)
                    times.append((perf_counter_ns()-now)/1000)
                results[method] = dict(rec, trials_us=times, median_us=median(times))
            assert results['tree']['bytes'] == min(x[1] for x in costs)+192
            assert results['tree']['bits'] == min(x[0] for x in costs)
            out.append(dict(b=b, B=B, tree_frontier=costs, **results))
            print(b, B, results['tree']['bytes'], results['code']['bytes'], flush=True)
    return out


def sarcos():
    from real_data import load
    from batch_replay import unpack, SEED, IDX
    import numpy as np
    import os
    fold = 0
    # Same Gaussian fit, observation model and seeds as batch_replay.
    train,val,test,meta=load('sarcos',os.environ['DATA_ROOT'],fold)
    eig,V=np.linalg.eigh(train.T@train/len(train))
    U=(V[:,-3:]*np.sqrt(.9*eig[-3:])).reshape(7,4,3)
    H=1.-np.sum(U**2,axis=-1)
    assert H.min()>0 and np.linalg.svd(U,compute_uv=False).min()>1.e-9
    D=np.eye(4)/H[:,:,None]
    public=np.eye(3)+sum(U[i].T@np.diag(1/(1+H[i]))@U[i] for i in range(7))

    def sample(X,seed):
        rng=np.random.default_rng(seed)
        x=X.reshape(-1,7,4)
        h=x+rng.normal(size=x.shape)
        G=rng.normal(size=(*x.shape,4))
        J=.25*np.eye(4)+G@G.swapaxes(-1,-2)/4
        h1=np.einsum('nsij,nsj->nsi',J,x)+np.einsum('nsij,nsj->nsi',np.linalg.cholesky(J),rng.normal(size=x.shape))
        ans=[]
        for u in [0,1]:
            A=np.broadcast_to(D+np.eye(4),J.shape)+u*J
            C=np.linalg.inv(A)
            T=C@(D@U)
            z=h+u*h1
            b=np.einsum('nsij,nsi->nsj',T,z)
            loc=np.einsum('nsij,nsj->nsi',C,z)
            K=(D@U).swapaxes(1,2)@(U-T)
            ans.append((C,T,loc,b,K))
        W=ans[1][-1]-ans[0][-1]
        return x,h,J,h1,ans,W[:,:,IDX[0],IDX[1]]

    def get_block(Z,mask):
        x,h,J,h1,ans,W=Z
        ids=np.asarray([bool(mask>>i&1) for i in range(7)])
        _,T,loc,b,_=[np.where(ids.reshape((1,7)+(1,)*(a.ndim-2)),c,a) for a,c in zip(ans[0],ans[1])]
        return T,loc,b,W*ids[None,:,None]

    v = sample(val, SEED)
    z = sample(test, SEED+1)
    # Envelopes from validation only, over both active and inactive modes.
    envelope = np.r_[np.maximum(abs(v[4][0][3]).max(axis=(0,1)),
                                  abs(v[4][1][3]).max(axis=(0,1))),
                     abs(v[-1]).max(axis=(0,1))]
    assert envelope.min() > 0
    del v
    n = len(test)
    rows = []
    for layout in combinations(range(7),4):
        roles = list(layout)+sorted(set(range(7))-set(layout))
        T, loc, b, w = get_block(z, sum(1 << i for i in layout))
        raw = np.concatenate([b[:, roles], w[:, roles]], axis=2)
        J = public+unpack(w.sum(axis=1))
        cov = np.linalg.inv(J)
        mu = cov@b.sum(axis=1)[...,None]

        def mse(u):
            return float(np.mean((loc+(T@u[:,None])[:,:,:,0]-z[0])**2))

        clipped = abs(raw) > envelope
        row = dict(layout=roles, exact_mse=mse(mu), b_clips=int(clipped[:,:,:3].sum()),
                   x_clips=int(clipped[:,:4,3:].sum()), levels=[])
        for bits in (8, 12, 16, 20, 24):
            q = (1 << bits)-1
            cells = np.rint(np.clip((raw/envelope+1)*.5,0,1)*q).astype(np.int64)
            cells[:,4:,3:] = 0
            sums = cells.sum(axis=1)
            # Every endpoint is checked inside route. Full test replay uses
            # the same integer sums without serializing each example.
            for coded in (False, True):
                rec, result = route(bits,cells[:32],coded)
                assert np.array_equal(result,sums[:32])
            moved = (2*sums/q-np.array([7]*3+[4]*6))*envelope
            approx = public+unpack(moved[:,3:])
            eig = np.linalg.eigvalsh(approx)
            invalid = int(np.any(eig<=0,axis=1).sum())
            level = dict(bits=bits,invalid=invalid, minimum=float(eig.min()))
            if not invalid:
                got = np.linalg.solve(approx,moved[:,:3,None])
                # KL(true || approximate) via generalized eigenvalues.
                L = np.linalg.cholesky(cov)
                mat = L.swapaxes(-1,-2)@approx@L
                e = np.linalg.eigvalsh(mat)-1.
                err = (mu-got).swapaxes(-1,-2)@approx@(mu-got)
                kl = .5*((e-np.log1p(e)).sum(axis=1)+err[:,0,0])
                level.update(mse=mse(got), kl=float(kl.mean()), kl_max=float(kl.max()))
            row['levels'].append(level)
        rows.append(row)
        print(layout, row['levels'][2],flush=True)
    return dict(n=n, ranges=envelope.tolist(), layouts=rows)


if __name__ == '__main__':
    Path('digital.json').write_text(json.dumps(dict(packets=packets(),sarcos=sarcos()),
                                                 allow_nan=False,indent=2)+'\n')
