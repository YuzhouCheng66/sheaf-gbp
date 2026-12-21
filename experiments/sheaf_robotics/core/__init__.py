"""Additive extrinsic statistics and decoder-side message transforms."""
import numpy as np

def aggregate(eta, precision, edges):
    """Exact inward pass for diagonal equality factors. One root, no prior."""
    h, p = np.asarray(eta), np.asarray(precision)
    if h.shape != p.shape or h.ndim != 2 or not len(h):
        raise ValueError("expected two nonempty N by d arrays")
    n = len(h)
    graph = [[] for _ in range(n)]
    for i,j in edges:
        i, j = int(i), int(j)
        if not (0 <= i < n and 0 <= j < n) or i == j:
            raise ValueError("invalid tree edge")
        graph[i].append(j)
        graph[j].append(i)
    order = [0]
    parent = {0:None}
    for i in order:
        for j in graph[i]:
            if j == parent[i]:
                continue
            if j in parent:
                raise ValueError("cycle or duplicate edge")
            parent[j] = i
            order.append(j)
    if len(order) != n:
        raise ValueError("disconnected")
    def inward(z):
        a = z.astype(np.result_type(z.dtype, np.float64), copy=True)
        for i in order[:0:-1]:
            a[parent[i]] += a[i]
        return a[0].copy()
    return inward(h), inward(p)

def encode_decision(target, reference):
    """Support of the ternary (or other finite alphabet) correction."""
    if np.shape(target) != np.shape(reference):
        raise ValueError("decision shape mismatch")
    return np.not_equal(target,reference)

def pullback(H, y, precision):
    """Natural parameters from a projected Gaussian observation."""
    H, y, precision = map(np.asarray, (H,y,precision))
    adj = H.swapaxes(-1,-2) @ precision
    return (adj @ y[...,None])[...,0], adj @ H

def conditional_rows(A,B,tol=1e-10):
    """Exact query modulo receiver side information. Returns encoder, new and local decoders."""
    a,b = np.asarray(A,float),np.asarray(B,float)
    local = a @ np.linalg.pinv(b,rcond=tol)
    u,s,vt = np.linalg.svd(a-local@b, full_matrices=False)
    keep = s > tol*max(1.,np.linalg.norm(a))
    return vt[keep], u[:,keep]*s[keep], local

def recover(precision,eta):
    """Solve for a proper Gaussian posterior mean, possibly batched."""
    return np.linalg.solve(precision,np.asarray(eta)[...,None])[...,0]
