"""Exact Gaussian cavity messages on a communication tree of vector sites.

Sites are numbered from zero. The tree need not contain the precision edges.
Static, public data are J0, the tree, the update site s and the local map E.
Only site s uses the numerical Delta. Each site reads its own block of h.
The protocol (static vs changing precision) is agreed before each solve.

For A separated from its complement B, choose orthonormal columns V spanning
row(J0[B,A]). The interface y = V.T @ x_A is sufficient for every cross term.
A cavity message represents y under the isolated law on A. Distinct incoming
cavities are coupled locally using *all* their original cross terms.

Modes:
  compressed  send cavity means and upper triangles of covariance corrections
              in the public Woodbury subspace, if precision changes.
  full        send cavity means and upper triangles of entire covariances.
  feedback    collect static cavity means toward s. In the return pass send
              posterior interface means, sufficient for conditional-mean reads.

Run this file directly for deterministic small tests. NumPy is the sole dependency.
"""
import operator

import numpy as np


def _symmetric(A):
    return 0.5 * (A + A.T)


def _spd(A, n, name):
    A = np.asarray(A, dtype=float)
    if (A.shape != (n, n) or not np.isfinite(A).all()
            or not np.allclose(A, A.T, rtol=1e-11, atol=1e-13)):
        raise ValueError(f"{name} must be a finite symmetric {n} by {n} matrix")
    A = _symmetric(A)
    np.linalg.cholesky(A)
    return A


def _rank(singular, shape, scale=0.0):
    if not len(singular):
        return 0
    tol = np.finfo(float).eps * max(shape) * max(singular[0], scale)
    return int(np.count_nonzero(singular > tol))


def _triangle(d):
    return np.triu_indices(d)


class _Channel:
    """Cache fixed at setup. V is supported on the source component."""

    def __init__(self, J, idx, basis, update, active):
        self.V = np.zeros((J.shape[0], basis.shape[1]))
        self.V[idx] = basis
        r = basis.shape[1]
        self.W = np.empty((r, 0))
        self.M0 = self.P0 = np.empty((0, 0))
        if not r:
            return
        QinvV = np.linalg.solve(J[np.ix_(idx, idx)], basis)
        self.M0 = _symmetric(basis.T @ QinvV)
        self.P0 = _symmetric(np.linalg.solve(self.M0, np.eye(r)))
        if active:
            Z = QinvV.T @ update[idx]
            U, sigma, _ = np.linalg.svd(Z, full_matrices=False)
            # Avoid promoting cancellation residuals to full rank when Z = 0.
            scale = np.linalg.norm(QinvV) * np.linalg.norm(update[idx])
            self.W = U[:, :_rank(sigma, (len(idx), *Z.shape), scale)]
        self.upper = _triangle(r)
        self.small = _triangle(self.W.shape[1])

    def send(self, K, f, L, mode, changing):
        """Map the local Gaussian into the outgoing interface and pack it."""
        r, t = self.W.shape
        if not r:
            return np.empty(0)
        if mode == "full":
            sol = np.linalg.solve(K, np.column_stack((f, L.T)))
            M = _symmetric(L @ sol[:, 1:])
            return np.concatenate((L @ sol[:, 0], M[self.upper]))
        if mode == "compressed" and changing and t:
            # Woodbury gives M-M0 = W C W.T. Compute C without forming M.
            Lw = self.W.T @ L
            sol = np.linalg.solve(K, np.column_stack((f, Lw.T)))
            C = _symmetric(Lw @ sol[:, 1:] - self.W.T @ self.M0 @ self.W)
            return np.concatenate((L @ sol[:, 0], C[self.small]))
        return L @ np.linalg.solve(K, f)

    def unpack(self, data, mode):
        """Decode actual received scalars to cavity precision and information."""
        r, t = self.W.shape
        if data.size == r:
            return self.P0, self.P0 @ data
        full = mode == "full"
        size, tri = (r, self.upper) if full else (t, self.small)
        M = np.empty((size, size))
        M[tri] = data[r:]
        M[tri[1], tri[0]] = data[r:]
        if not full:
            M = self.M0 + self.W @ M @ self.W.T
        P = _symmetric(np.linalg.solve(M, np.eye(r)))
        return P, P @ data[:r]


class _Site:
    """Static local factors in coordinates (x_a, y_{c1}, ..., y_{ck})."""

    def __init__(self, a, J, own, neighbors, channels):
        self.own = own
        self.d = own.stop - own.start
        self.block = {}
        Gs = [np.zeros((J.shape[0], self.d))]
        Gs[0][own] = np.eye(self.d)
        end = self.d
        for b in neighbors:
            V = channels[b, a].V
            Gs.append(V)
            self.block[b] = slice(end, end + V.shape[1])
            end += V.shape[1]
        G = np.column_stack(Gs)
        self.K = _symmetric(G.T @ J @ G)
        self.keep, self.out = {}, {}
        for b, part in self.block.items():
            # Remove the internal quadratic terms of each branch. Its incoming
            # cavity supplies them. Preserve the inter-branch interactions.
            self.K[part, part] = 0.
            self.keep[b] = np.r_[0:part.start, part.stop:end]
            self.out[b] = channels[a, b].V.T @ G

    def assemble(self, h_local, update, incoming):
        K = self.K.copy()
        f = np.zeros(K.shape[0])
        f[:self.d] = h_local
        if update is not None:
            K[:self.d, :self.d] += update
        for b, (P, info) in incoming.items():
            part = self.block[b]
            K[part, part], f[part] = P, info
        return K, f

    def cavity(self, b, K, f):
        # Removing b also removes its interactions with all other branches.
        keep = self.keep[b]
        return K[np.ix_(keep, keep)], f[keep], self.out[b][:, keep]

    def conditional(self, parent, outside_mean, K, f):
        keep, cut = self.keep[parent], self.block[parent]
        z = np.empty_like(f)
        z[cut] = outside_mean
        z[keep] = np.linalg.solve(K[np.ix_(keep, keep)],
                                  f[keep] - K[keep, cut] @ outside_mean)
        return z


class _Tree:
    def __init__(self, J0, dims, edges, s, E):
        dims = tuple(map(operator.index, dims))
        n, N = len(dims), sum(dims)
        s = operator.index(s)
        if not n or min(dims) < 1 or not 0 <= s < n:
            raise ValueError("invalid dimensions or update site")
        J = _spd(J0, N, "J0")
        ends = np.cumsum((0,) + dims)
        own = [slice(ends[i], ends[i+1]) for i in range(n)]
        if E is None:
            E = np.eye(dims[s])
        E = np.array(E, dtype=float, copy=True)
        if E.ndim != 2 or E.shape[0] != dims[s] or not np.isfinite(E).all():
            raise ValueError("E must have shape (dims[s], p) with finite entries")
        update = np.zeros((N, E.shape[1]))
        update[own[s]] = E
        self.N, self.s, self.E = N, s, E

        neighbors = [[] for _ in range(n)]
        for a, b in edges:
            a, b = operator.index(a), operator.index(b)
            if not (0 <= a < n and 0 <= b < n) or a == b or b in neighbors[a]:
                raise ValueError("invalid tree edge")
            neighbors[a].append(b)
            neighbors[b].append(a)
        order, parent, children = [s], {s: None}, [[] for _ in range(n)]
        for a in order:
            neighbors[a].sort()
            for b in neighbors[a]:
                if b == parent[a]:
                    continue
                if b in parent:
                    raise ValueError("cycle in communication tree")
                order.append(b)
                parent[b] = a
                children[a].append(b)
        if len(order) != n:
            raise ValueError("disconnected communication tree")
        self.order, self.parent, self.children = order, parent, children

        channels = {}
        subtree = [np.zeros(N, dtype=bool) for _ in range(n)]
        for a in reversed(order[1:]):
            b = parent[a]
            subtree[a][own[a]] = True
            subtree[b] |= subtree[a]
            A, B = np.flatnonzero(subtree[a]), np.flatnonzero(~subtree[a])
            cross = J[np.ix_(B, A)]
            U, sigma, Vt = np.linalg.svd(cross, full_matrices=False)
            r = _rank(sigma, cross.shape)
            channels[a, b] = _Channel(J, A, Vt[:r].T, update, False)
            channels[b, a] = _Channel(J, B, U[:, :r], update, True)

        self.r = {e: c.W.shape[0] for e, c in channels.items()}
        self.t = {e: c.W.shape[1] for e, c in channels.items()}
        self.channels = channels
        self.sites = [_Site(a, J, own[a], neighbors[a], channels) for a in range(n)]
        # The dense embedding matrices are only used to compile local maps.
        for channel in channels.values():
            del channel.V

    def solve(self, h, Delta=None, mode="compressed"):
        """Return the full posterior mean and a dict of actual 1-D payloads."""
        if mode not in ("compressed", "full", "feedback"):
            raise ValueError("unknown protocol mode")
        h = np.asarray(h, dtype=float)
        if h.shape != (self.N,) or not np.isfinite(h).all():
            raise ValueError("h must be a finite vector of length sum(dims)")
        changing = Delta is not None
        root_update = None
        if changing:
            D = _spd(Delta, self.E.shape[1], "Delta")
            root_update = self.E @ D @ self.E.T

        data = {}
        def local(a, sources):
            site = self.sites[a]
            incoming = {b: self.channels[b, a].unpack(data[b, a], mode)
                        for b in sources}
            return site.assemble(h[site.own], root_update if a == self.s else None,
                                 incoming)

        # Children send isolated cavity laws. Their static covariance is public.
        for a in reversed(self.order[1:]):
            b = self.parent[a]
            K, f = local(a, self.children[a])
            args = self.sites[a].cavity(b, K, f)
            data[a, b] = self.channels[a, b].send(*args, mode, changing)

        mean = np.empty_like(h)
        for a in self.order:
            site, b = self.sites[a], self.parent[a]
            if mode == "feedback" and b is not None:
                # E[x | y_parent] is affine. Evaluating it at the parent-side
                # posterior interface mean recovers E[x] by iterated expectation.
                K, f = local(a, self.children[a])
                z = site.conditional(b, data[b, a], K, f)
            else:
                K, f = local(a, site.block)
                z = np.linalg.solve(K, f)
            mean[site.own] = z[:site.d]
            for c in self.children[a]:
                if mode == "feedback":
                    data[a, c] = site.out[c] @ z
                else:
                    args = site.cavity(c, K, f)
                    data[a, c] = self.channels[a, c].send(*args, mode, changing)
        return mean, data


def prepare(J0, dims, edges, s, E=None):
    """Compile static local maps. The target is (J0 + E_s Delta E_s.T)^-1 h."""
    return _Tree(J0, dims, edges, s, E)


def _test():
    rng = np.random.default_rng(27814)
    for dims, edges, s in [([2], [], 0), ([3, 2, 3], [(0, 1), (1, 2)], 1),
                            ([2, 3, 1, 2, 2], [(1, 0), (1, 2), (3, 1), (4, 3)], 4)]:
        n = sum(dims)
        G = rng.normal(size=(n, n))
        J = G.T @ G + np.eye(n)
        for base in [J, np.eye(n), np.eye(n) + G[:1].T @ G[:1]]:
            for p in (1, dims[s]):
                E = rng.normal(size=(dims[s], p))
                obj = prepare(base, dims, edges, s, E)
                h = rng.normal(size=n)
                for D in (None, np.eye(p) * 0.7):
                    oracle = base.copy()
                    if D is not None:
                        start = sum(dims[:s])
                        loc = slice(start, start + dims[s])
                        oracle[loc, loc] += E @ D @ E.T
                    for mode in ("compressed", "full", "feedback"):
                        mean, data = obj.solve(h, D, mode)
                        np.testing.assert_allclose(mean, np.linalg.solve(oracle, h),
                                                   atol=1e-11, rtol=1e-11)
                        assert data.keys() == obj.r.keys()
                        for e, vec in data.items():
                            r = obj.r[e]
                            k = (r if mode == "full" else obj.t[e] if
                                 mode == "compressed" and D is not None else 0)
                            assert vec.shape == (r + k * (k + 1) // 2,)
    print("Gaussian tree protocol tests passed")


if __name__ == "__main__":
    _test()
