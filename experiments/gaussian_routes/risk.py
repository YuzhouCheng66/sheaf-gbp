"""Requested marginal uncertainties after one private precision change.

Use the same undirected communication tree as the mean protocol, rooted at s.
Site s alone sees Delta. Embed the local E at rows s to obtain U, and put
C = inv(J0), D = C U, M = inv(inv(Delta) + U.T C U). Then the new covariance
is C - D M D.T. A request tr(F Cov_ii) needs a single inner product of M
with D_i.T F D_i, in addition to a public baseline.

Compile each subtree's requested functionals into an orthonormal row basis.
If the parent received B @ svec(M), the child basis is A @ B, and the parent
sends A times its *received* vector. Coordinates are nested by construction.
Only outward edges appear in plan.q and in the actual payload dictionary.
Rank counts real scalars, not finite-bit packets, routing costs or setup work.
The communication tree need not coincide with the nonzeros of J0.
"""
import operator

import numpy as np


def _sym(A):
    return (A + A.T) * 0.5


def _spd(A, n, name):
    A = np.asarray(A, dtype=float)
    if (A.shape != (n, n) or not np.isfinite(A).all()
            or not np.allclose(A, A.T, atol=1e-13, rtol=1e-11)):
        raise ValueError(f"{name} must be a finite symmetric {n} by {n} matrix")
    return np.linalg.cholesky(_sym(A))


def _root_tree(n, edges, s):
    graph = [set() for _ in range(n)]
    for u, v in edges:
        u, v = operator.index(u), operator.index(v)
        if not (0 <= u < n and 0 <= v < n) or u == v or v in graph[u]:
            raise ValueError("invalid tree edge")
        graph[u].add(v)
        graph[v].add(u)
    order, parent = [s], {s: None}
    children = [[] for _ in range(n)]
    for u in order:
        for v in sorted(graph[u]):
            if v == parent[u]:
                continue
            if v in parent:
                raise ValueError("cycle in communication tree")
            parent[v] = u
            children[u].append(v)
            order.append(v)
    if len(order) != n:
        raise ValueError("disconnected communication tree")
    return order, parent, children


def _requests(B, D, request, tri, scale):
    """Return baseline and rows in Frobenius-isometric symmetric coordinates."""
    if request == "trace":
        return np.array([np.trace(B)]), (D.T @ D)[tri][None, :] * scale
    if request == "block":
        i, j = np.triu_indices(len(B))
    elif request == "diag":
        i = j = np.arange(len(B))
    elif request == "first":
        i = j = np.array([0])
    else:
        raise ValueError("request must be diag, block, trace or first")
    # Off-diagonal entries use F=(e_i e_j.T + e_j e_i.T)/2.  The sqrt(2)
    # weighting on *both* svec arguments preserves the Frobenius product.
    a, b = tri
    i, j = i[:, None], j[:, None]
    rows = 0.5 * (D[i, a] * D[j, b] + D[i, b] * D[j, a]) * scale
    return B[i, j].ravel(), rows


class _Plan:
    def __init__(self, J0, dims, edges, s, E, request):
        dims = tuple(map(operator.index, dims))
        n, N = len(dims), sum(dims)
        self.s = s = operator.index(s)
        if not n or min(dims) < 1 or not 0 <= s < n:
            raise ValueError("invalid dimensions or update site")
        order, parent, children = _root_tree(n, edges, s)
        self.order, self.parent, self.children = order, parent, children
        lo = np.cumsum((0,) + dims)
        sites = [slice(lo[i], lo[i + 1]) for i in range(n)]
        E = np.eye(dims[s]) if E is None else np.asarray(E, dtype=float)
        if E.ndim != 2 or E.shape[0] != dims[s] or not np.isfinite(E).all():
            raise ValueError("E must have shape (dims[s], p) and finite entries")
        self.p = p = E.shape[1]
        self.tri = np.triu_indices(p)
        self.scale = np.where(self.tri[0] == self.tri[1], 1., np.sqrt(2.))
        L = _spd(J0, N, "J0")
        Linv = np.linalg.solve(L, np.eye(N))
        C = Linv.T @ Linv
        D = C[:, sites[s]] @ E
        self.gram = _sym(E.T @ D[sites[s]])

        # Suppress cancellation at the scale of the public matrix product.
        # This is a numerical rank convention, not an exact symbolic rank test.
        eps = np.finfo(float).eps
        noise = eps * max(N, p) * np.linalg.norm(C[:, sites[s]]) * np.linalg.norm(E)
        D[np.linalg.norm(D, axis=1) <= noise] = 0.
        self.base, rows = {}, {}
        for i, block in enumerate(sites):
            self.base[i], rows[i] = _requests(C[block, block], D[block], request,
                                              self.tri, self.scale)

        # Use the original rows, never a stack of separately normalized child
        # bases. Scaling near-dependent directions independently can promote
        # roundoff to spurious dimensions at an ancestor.
        sub = {i: [i] for i in order}
        for i in reversed(order[1:]):
            sub[parent[i]].extend(sub[i])
        self.q, self.send, self.read = {}, {}, {}
        basis = {s: np.eye(len(self.scale))}
        for i in order:
            B = basis.pop(i)
            self.read[i] = rows[i] @ B.T
            for j in children[i]:
                stack = np.vstack([rows[k] for k in sub[j]])
                projected = stack @ B.T
                _, sig, Vt = np.linalg.svd(projected, full_matrices=False)
                # Use the unprojected scale even for a numerically null image.
                tol = 8 * eps * max(N, *stack.shape) * np.linalg.norm(stack)
                q = int(np.count_nonzero(sig > tol))
                A = Vt[:q].copy()
                self.q[i, j], self.send[i, j] = q, A
                basis[j] = A @ B

    def _origin(self, Delta):
        # Cholesky form of M avoids explicitly inverting the private update.
        L = _spd(Delta, self.p, "Delta")
        core = np.eye(self.p) + L.T @ self.gram @ L
        M = _sym(L @ np.linalg.solve(core, L.T))
        return M[self.tri] * self.scale

    def solve(self, Delta):
        """Return per-site request arrays and actual 1-D outward messages."""
        answers, data = {}, {}
        for i in self.order:
            incoming = self._origin(Delta) if i == self.s else data[self.parent[i], i]
            answers[i] = self.base[i] - self.read[i] @ incoming
            for j in self.children[i]:
                data[i, j] = self.send[i, j] @ incoming
        return answers, data


def prepare(J0, dims, edges, s, E=None, request="diag"):
    """Compile a public plan for SPD J0, SPD updates and a fixed request.

    The site rows of E form a dims[s] by p map, defaulting to identity.
    Output is in local coordinate order. 'block' uses np.triu_indices order.
    'first' and 'trace' return length-one arrays. All sites request the same
    kind of quantity, even when their dimensions differ.
    """
    return _Plan(J0, dims, edges, s, E, request)


def _test():
    rng = np.random.default_rng(27815)
    dims, edges, s = [2, 1, 3, 2], [(0, 1), (3, 1), (2, 0)], 2
    N = sum(dims)
    G = rng.normal(size=(N, N))
    base = G.T @ G + np.eye(N)
    loc = slice(3, 6)
    for J in (base, np.eye(N)):
        for E in (np.eye(3), np.ones((3, 2)), rng.normal(size=(3, 2))):
            for request in ("diag", "block", "first", "trace"):
                plan = prepare(J, dims, edges, s, E, request)
                for _ in range(2):
                    L = rng.normal(size=(E.shape[1], E.shape[1]))
                    delta = L.T @ L + np.eye(len(L))
                    oracle = J.copy()
                    oracle[loc, loc] += E @ delta @ E.T
                    cov = np.linalg.inv(oracle)
                    ans, data = plan.solve(delta)
                    assert set(data) == set(plan.q) == {(2, 0), (0, 1), (1, 3)}
                    for edge, vec in data.items():
                        assert vec.shape == (plan.q[edge],)
                        if np.array_equal(J, np.eye(N)):
                            assert vec.size == 0
                    off = 0
                    for i, d in enumerate(dims):
                        B = cov[off:off+d, off:off+d]
                        ref = {"diag": B.diagonal(), "block": B[np.triu_indices(d)],
                               "first": B.diagonal()[:1], "trace": [np.trace(B)]}
                        np.testing.assert_allclose(ans[i], ref[request], atol=1e-11, rtol=1e-11)
                        off += d
    # Three outer products spanning Sym(2), with only one needed on each leaf.
    C = np.eye(5)
    C[2:, :2] = 0.1 * np.array([[1, 0], [0, 1], [1, 1]])
    C[:2, 2:] = C[2:, :2].T
    plan = prepare(np.linalg.inv(C), [2, 1, 1, 1], [(0, 1), (1, 2), (1, 3)], 0)
    assert plan.q == {(0, 1): 3, (1, 2): 1, (1, 3): 1}
    print("Gaussian uncertainty protocol tests passed")


if __name__ == "__main__":
    _test()
