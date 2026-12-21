"""Positive binary Ising trees. Run once from relay, one Python process.
No data inputs. Exact float64 sums over all leaf and branch assignments.
All rank tolerances are absolute in +/-1 spin coordinates. Conditional
mean losses are E ||prediction - E[Y|leaves]||^2 / (# hidden spins).
'pair', 'all' and 'sparse' refer to extra leaf monomials beyond 1,Z.
Their ranks concern the fitted correction, not their approximation error.
"""
from pathlib import Path
from functools import lru_cache
from itertools import combinations
import csv
import numpy as np

TOL = 1.e-11
SEED = 785391
REPS = 8
OUT = Path('results/shift/prism-tree.csv')


def shapes(m):
    # Leaf numbers 0..m-1. Branch numbers m..m+b-1. Midpoints appended later.
    if m == 2:
        yield 'path', 0, [(0, 1)]
        return
    yield 'star', 1, [(i, m) for i in range(m)]
    if m >= 4:
        b = m-2
        edges = [(m+i, m+i+1) for i in range(b-1)]
        edges += [(0, m), (1, m), (m-2, m+b-1), (m-1, m+b-1)]
        edges += [(j+1, m+j) for j in range(1, b-1)]
        yield 'caterpillar', b, edges
    if m >= 5:
        edges = [(m, m+1), (0, m), (1, m)]
        edges += [(i, m+1) for i in range(2, m)]
        yield 'mixed', 2, edges
    if m >= 6:
        # Three cherries attached to a common centre, split the last
        # leaf once more when m=7. All internal nodes have degree three.
        edges = [(m, m+i) for i in range(1, 4)]
        edges += [(i, m+1+i//2) for i in range(5)]
        if m == 6:
            edges += [(5, m+3)]
        else:
            edges += [(m+3, m+4), (5, m+4), (6, m+4)]
        yield 'balanced', m-2, edges


def adjacency(n, edges):
    adj = [[] for _ in range(n)]
    assert len(edges) == n-1
    for i, j in edges:
        adj[i].append(j)
        adj[j].append(i)
    return adj


def skeleton_checks(m, b, edges):
    adj = adjacency(m+b, edges)
    assert all(len(a) == 1 for a in adj[:m])
    assert all(len(a) >= 3 for a in adj[m:])
    return adj


def sparse_terms(m, adj, root):
    # Fixed without using any model parameters. Return closest descendant
    # leaf in each child subtree. Break distance ties by leaf number.
    terms = [(root, i) for i in range(m) if i != root]

    def visit(v, parent):
        if v < m:
            return 0, v
        children = sorted(visit(w, v) for w in adj[v] if w != parent)
        i, j = children[0][1], children[1][1]
        terms.extend([(i, j), (root, i, j)])
        return 1 + children[0][0], i

    visit(adj[root][0], root)
    assert len(set(tuple(sorted(a)) for a in terms)) == len(terms)
    assert len(terms) == m-1 + 2*(len(adj)-m)
    return terms


def spins(n):
    # Most significant m bits index leaf assignments.
    return (((np.arange(1 << n)[:, None] >> np.arange(n-1, -1, -1)) & 1)*2.-1.)


def sv(A):
    return np.linalg.svd(A, compute_uv=False)


def nr(s):
    return int(np.sum(s > TOL))


def vec(v):
    return ' '.join(format(t, '.16g') for t in np.ravel(v))


def sup(A):
    return float(np.max(np.abs(A), initial=0.))


def postmean(table, p, m, b):
    num = (p[:, None]*table).reshape(1 << m, 1 << b, -1).sum(axis=1)
    return num / p.reshape(1 << m, 1 << b).sum(axis=1)[:, None]


def tree_prediction(m, adj, var, mu, z):
    """Gaussian surrogate from just node moments and adjacent covariance.
    First compute the product of edge correlations along every path.
    Separately run exact directed Gaussian BP in standardized coordinates.
    """
    sd = np.sqrt(np.diag(var))
    corr = var / np.outer(sd, sd)
    n = len(adj)
    paths = np.eye(n)
    edge_min = min(abs(corr[i, j]) for i, row in enumerate(adj) for j in row)
    for i in range(n):
        stack = [(i, -1)]
        while stack:
            j, parent = stack.pop()
            for k in adj[j]:
                if k != parent:
                    paths[i, k] = paths[i, j] * corr[j, k]
                    stack.append((k, j))
    X = (z-mu[:m]) / sd[:m]
    W = np.linalg.solve(paths[:m, :m], paths[:m, m:])
    pred = mu[m:] + (X @ W)*sd[m:]

    # A directed message is a quadratic likelihood for the recipient's
    # standardized scalar state, represented by precision and linear term.
    @lru_cache(None)
    def message(i, j):
        r = corr[i, j]
        s = 1.-r*r
        if i < m:
            return r*r/s, (r/s)*X[:, i]
        precision, linear = incoming(i, j)
        d = 1.+s*precision
        return r*r*precision/d, (r/d)*linear

    def incoming(i, skip):
        precision = 0.
        linear = np.zeros(len(z))
        for k in adj[i]:
            if k == skip:
                continue
            a, t = message(k, i)
            precision += a
            linear += t
        return precision, linear

    bp = np.empty_like(pred)
    for i in range(m, n):
        precision, linear = incoming(i, -1)
        bp[:, i-m] = mu[i] + sd[i]*linear/(1.+precision)
    return bp, pred, sup(paths-corr), edge_min, message.cache_info().currsize


def fit(A, y, rootp):
    weight = np.linalg.lstsq(A*rootp, y*rootp, rcond=1.e-13)[0]
    return A @ weight


def one(m, b, topo, edges, tid, rep, mode):
    # Same underlying couplings and candidate biases across modes for a
    # given topology and repetition. No rank-based retries or exclusions.
    rng = np.random.default_rng(np.random.SeedSequence([SEED, m, tid, rep]))
    adj = skeleton_checks(m, b, edges)
    e = len(edges)
    n, t = m+b, b+e
    a, c = np.asarray(edges, dtype=int).T
    full_edges = [(i, n+k) for k, edge in enumerate(edges) for i in edge]
    full_adj = adjacency(n+e, full_edges)

    def signed(lo, hi, size):
        return rng.uniform(lo, hi, size) * rng.choice([-1., 1.], size)

    J = signed(.77, 1.14, (e, 2))
    h = signed(.07, .28, n)
    mid = signed(.13, .37, e)
    order = rng.permutation(e)
    if mode == 'zero':
        h[:] = 0.
    q = dict(zero=0, endpoints=0, partial=e//2, biased=e)[mode]
    mid[order[q:]] = 0.
    expected = b+q

    # Conditional on skeleton state x, midpoints are independent. Sum
    # their exponentials exactly, keeping means for subsequent moments.
    x = spins(n)
    eta = mid + x[:, a]*J[:, 0] + x[:, c]*J[:, 1]
    logp = x @ h + np.logaddexp(eta, -eta).sum(axis=1)
    p = np.exp(logp-logp.max())
    p /= p.sum()
    midmean = np.tanh(eta)
    table = np.column_stack([x, midmean])
    mu = p @ table
    centred = table - mu
    V = centred.T @ (p[:, None]*centred)
    ix = np.arange(n, n+e)
    V[ix, ix] += p @ (1.-midmean**2)
    z = x[::(1 << b), :m]
    leaf_p = p.reshape(1 << m, 1 << b).sum(axis=1)
    rootp = np.sqrt(leaf_p)[:, None]
    y = postmean(table[:, m:], p, m, b)
    A = np.column_stack([np.ones(len(z)), z])
    affine = fit(A, y, rootp)
    bp, path, path_gap, edge_min, msg = tree_prediction(m, full_adj, V, mu, z)
    r = y-affine
    weighted = r*rootp
    spec = sv(weighted)
    denom = float(t)
    base = np.sum(weighted**2)/denom
    bayes = np.sum(leaf_p[:, None]*(1.-y*y))/denom
    def risk(pred):
        return float(np.sum(leaf_p[:, None]*(pred-y)**2)/denom)

    # Independently expand E[Y | skeleton] = offset + Z D + F T.
    # Walsh coefficients are exact averages over the four endpoint pairs,
    # not expectations under the marginal law of the two endpoints.
    uv = spins(2)
    mono = np.column_stack([np.ones(4), uv, uv[:, 0]*uv[:, 1]])
    co = mono.T @ np.tanh(uv @ J.T + mid)/4.
    F = np.zeros((t, t))
    F[:b, :b] = np.eye(b)
    L = np.zeros((t, 1+m))
    L[b:, 0] = co[0]
    for k, (i, j) in enumerate(edges):
        for node, coeff in [(i, co[1, k]), (j, co[2, k])]:
            if node < m:
                L[b+k, node+1] += coeff
            else:
                F[b+k, node-m] += coeff
        F[b+k, b+k] = co[3, k]
    T = np.column_stack([x[:, m:], x[:, a]*x[:, c]])
    Tpost = postmean(T, p, m, b)
    Rt = Tpost-fit(A, Tpost, rootp)
    recon = A @ L.T + Tpost @ F.T

    pairs = list(combinations(range(m), 2))
    terms = pairs + list(combinations(range(m), 3))
    phi = np.column_stack([z[:, term].prod(axis=1) for term in terms])
    slot = {term: k for k, term in enumerate(terms)}
    cross = r.T @ (leaf_p[:, None]*phi)
    crossT = Rt.T @ (leaf_p[:, None]*phi)
    witness_ranks, basis_ranks, witness_mins, basis_mins = [], [], [], []
    for root in range(m):
        idx = [slot[tuple(sorted(u))] for u in sparse_terms(m, adj, root)]
        if root == 0:
            rootidx = idx
        hw, ht = sv(cross[:, idx]), sv(crossT[:, idx])
        witness_ranks.append(nr(hw))
        basis_ranks.append(nr(ht))
        if expected:
            witness_mins.append(hw[expected-1])
        basis_mins.append(ht[-1])

    row = dict(
        m=m, topology=topo, topology_id=tid, mode=mode, rep=rep,
        b=b, e=e, q=q, expected=expected, cap=3*m-5, targets=t,
        assignments=len(p), leaf_states=len(z), directed_messages=msg,
        min_prob=leaf_p.min(), min_abs_edge_corr=edge_min,
        covariance_diag_gap=sup(np.diag(V)+mu*mu-1),
        path_corr_gap=path_gap, path_ls_gap=sup(path-affine),
        bp_ls_gap=sup(bp-affine), bp_path_gap=sup(bp-path),
        affine_orth_gap=sup(A.T @ (leaf_p[:, None]*r)),
        affine_cond=np.linalg.cond(A*rootp),
        bayes_mse=bayes, affine_mse=base, bp_mse=risk(bp),
        clipped_bp_mse=risk(bp.clip(-1., 1.)),
        affine_total=bayes+base,
        q_numeric=int((np.abs(co[3])>TOL).sum()), tol=TOL,
        rank=nr(spec), rank_1e9=int((spec>1.e-9).sum()),
        rank_1e13=int((spec>1.e-13).sum()),
        smin=spec[expected-1] if expected else 0.,
        snull=spec[expected] if expected < len(spec) else 0.,
        singular=vec(spec), rank_F=nr(sv(F)),
        factor_gap=sup(cross-F @ crossT), posterior_gap=sup(recon-y),
        min_root_rank=min(witness_ranks), max_root_rank=max(witness_ranks),
        min_root_smin=min(witness_mins) if expected else 0.,
        min_T_rank=min(basis_ranks), min_T_smin=min(basis_mins),
        n_root_fail=sum(v!=expected for v in witness_ranks),
        n_T_fail=sum(v!=t for v in basis_ranks))
    for name, cols in [('pair', list(range(len(pairs)))),
                       ('all', list(range(len(terms)))),
                       ('sparse', rootidx)]:
        design = np.column_stack([A, phi[:, cols]])
        yfit = fit(design, y, rootp)
        correction = (yfit-affine)*rootp
        leftover = (y-yfit)*rootp
        fit_spec, h_spec = sv(correction), sv(cross[:, cols])
        err = risk(yfit)
        row.update({name+'_width': len(cols),
                    name+'_rank': nr(fit_spec),
                    name+'_cross_rank': nr(h_spec),
                    name+'_left_rank': nr(sv(leftover)),
                    name+'_mse': err,
                    name+'_total': bayes+err,
                    name+'_gain': base-err,
                    name+'_fraction': (base-err)/base if expected and base>0 else '',
                    name+'_pyth_gap': abs(base-err-np.sum(correction**2)/denom),
                    name+'_singular': vec(fit_spec),
                    name+'_cross_singular': vec(h_spec)})
    row.update(rank_ok=int(row['rank']==expected and row['q_numeric']==q and
                           row['rank_F']==expected and not row['n_root_fail'] and
                           not row['n_T_fail'] and
                           all(row[k]==expected for k in ['all_rank','sparse_rank',
                                                           'all_cross_rank','sparse_cross_rank'])),
               max_identity_gap=max(v for k,v in row.items() if k.endswith('_gap')),
               J=vec(J), h=vec(h), mid=vec(mid))
    return row


def main():
    rows = []
    for m in range(2, 8):
        for tid, (name, b, edges) in enumerate(shapes(m)):
            for mode in ('zero', 'endpoints', 'partial', 'biased'):
                if m == 2 and mode == 'partial':
                    continue
                for rep in range(REPS):
                    rows.append(one(m, b, name, edges, tid, rep, mode))
    assert len(rows) == 472
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(OUT, 'rows', len(rows), 'rank mismatches', sum(1-r['rank_ok'] for r in rows),
          'largest identity gap', max(r['max_identity_gap'] for r in rows), flush=True)


if __name__ == '__main__':
    main()
