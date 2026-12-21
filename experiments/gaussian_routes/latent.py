"""Two-pass Gaussian belief propagation for a shared latent variable.

z ~ N(0, I_r), x_i | z ~ N(U_i z, diag(H_i)) independently. Each site's
likelihood has information h_i and precision P_i + Delta_i. Only that site
uses its numerical update. The tree, active set, U, H and P are public.

Each directed edge carries a subtree likelihood of z, excluding its prior.
Full sends r information values and r(r+1)/2 upper-triangular precision values.
Compressed omits the latter exactly when the source side has no active site.
Stale deliberately freezes every Delta at zero, retaining the *same* h.
At fixed dimensions, setup and the online tree traversal are linear in the
number of sites. The online solves use only local d_i by d_i and r by r
matrices. Local factors and public edge precisions are cached at setup.
The returned packets are the actual dequantized vectors used by receivers.

With bits=b, the payload cost is b times the total vector lengths, excluding
headers, calibration, setup, route discovery and local computations. For b>=2
we use 2**b-1 equally spaced signed levels including zero and both endpoints,
one unused code, nearest-even rounding and saturation. One bit uses +/-bound.
After rounding, an indefinite received likelihood precision is projected to
the PSD cone. This deterministic local repair requires no transmitted data.
Quantized posterior covariances are approximations, not error certificates.
"""
import operator

import numpy as np


def _sym(A):
    return 0.5 * (A + A.T)


def _spd(A, d):
    A = np.asarray(A, dtype=float)
    if (A.shape != (d, d) or not np.isfinite(A).all() or
            not np.allclose(A, A.T, atol=1e-13, rtol=1e-11)):
        raise ValueError("expected finite symmetric precision of local size")
    A = _sym(A)
    return A, np.linalg.cholesky(A)


def _factor(U, H, P, L):
    # Local conditional x|z,h has covariance C and mean C h + T z.
    d = len(H)
    C = _sym(np.linalg.solve(P + np.diag(1.0 / H), np.eye(d)))
    T = C @ (U / H[:, None])
    # K = U.T (P^-1 + diag(H))^-1 U, written without subtracting
    # large nearly equal matrices. The corresponding information is T.T h.
    V = L.T @ U
    K = V.T @ np.linalg.solve(np.eye(d) + L.T @ (H[:, None] * L), V)
    return C, T, _sym(K)


def _tree(n, edges):
    adj = [set() for _ in range(n)]
    for i, j in edges:
        i, j = operator.index(i), operator.index(j)
        if not (0 <= i < n and 0 <= j < n) or i == j or j in adj[i]:
            raise ValueError("invalid tree edge")
        adj[i].add(j)
        adj[j].add(i)
    parent, children, order = {0: None}, [[] for _ in range(n)], [0]
    for i in order:
        # Order of the public edge list does not affect the tree schedule.
        for j in adj[i]:
            if j == parent[i]:
                continue
            if j in parent:
                raise ValueError("cycle in communication tree")
            order.append(j)
            parent[j] = i
            children[i].append(j)
    if len(order) != n:
        raise ValueError("disconnected communication tree")
    return order, parent, children


def _bound(x):
    x = float(x)
    if not 0.0 < x < np.inf:
        raise ValueError("bound must be finite and positive")
    return x


def _round(values, bits, bound):
    if bits == 1:
        return np.where(values >= 0, bound, -bound)
    q = (1 << (bits - 1)) - 1
    return np.rint(np.clip(values / bound, -1., 1.) * q) * (bound / q)


class _Plan:
    def __init__(self, U, H, P, edges, active, bound):
        n = len(U)
        if not n or len(H) != n or len(P) != n:
            raise ValueError("U, H and P need the same positive number of sites")
        self.bound = _bound(bound)
        self.active = frozenset(map(operator.index, active))
        if not self.active.issubset(range(n)):
            raise ValueError("invalid active site")
        self.order, self.parent, self.children = _tree(n, edges)
        self.U, self.H, self.P, self.base = [], [], [], []
        for i in range(n):
            u = np.array(U[i], dtype=float, copy=True)
            h = np.array(H[i], dtype=float, copy=True)
            if u.ndim != 2 or min(u.shape) < 1 or not np.isfinite(u).all():
                raise ValueError("U_i must be a finite d_i by r matrix")
            if i == 0:
                self.r = u.shape[1]
            if u.shape[1] != self.r or h.shape != (u.shape[0],):
                raise ValueError("inconsistent latent or local dimension")
            if not np.isfinite(h).all() or not (h > 0).all():
                raise ValueError("H_i must contain positive finite variances")
            p, L = _spd(P[i], len(h))
            self.U.append(u)
            self.H.append(h)
            self.P.append(p)
            self.base.append(_factor(u, h, p, L))

        self.n = n
        self.tri = np.triu_indices(self.r)
        self.eye = np.eye(self.r)
        # Compile public edge caches and active-side flags without enumerating
        # cuts. No online observation, including Delta, enters this stage.
        self.static, self.changed = {}, {}
        below = [int(i in self.active) for i in range(n)]
        sums = [entry[2].copy() for entry in self.base]
        for i in reversed(self.order[1:]):
            j = self.parent[i]
            sums[j] += sums[i]
            below[j] += below[i]
            self.static[i, j] = sums[i]
            self.changed[i, j] = bool(below[i])
            self.changed[j, i] = below[i] != len(self.active)
        self.static_cov = _sym(np.linalg.solve(self.eye + sums[0], self.eye))
        for i in self.order:
            # Prefix and suffix sums avoid subtracting two near-equal totals.
            incoming = self.base[i][2]
            if i:
                incoming = incoming + self.static[self.parent[i], i]
            for j in self.children[i]:
                self.static[i, j] = incoming
                incoming = incoming + sums[j]
            suffix = np.zeros_like(self.eye)
            for j in reversed(self.children[i]):
                self.static[i, j] = self.static[i, j] + suffix
                suffix += sums[j]

    def solve(self, h, delta, mode="compressed", bits=None, *, bound=None):
        """Return local means, local covariance blocks and transmitted vectors.

        In compressed/full mode supply exactly one SPD increment per active
        site. Stale ignores delta. Passing bound here overrides the public
        default for one complete solve. Distributions are not clipped when
        bits is None.
        """
        if mode not in ("compressed", "full", "stale"):
            raise ValueError("mode must be compressed, full or stale")
        if len(h) != self.n:
            raise ValueError("one information vector per site required")
        if bits is not None:
            bits = operator.index(bits)
            if not 1 <= bits <= 53:
                raise ValueError("bits must be in [1,53]")
        bound = self.bound if bound is None else _bound(bound)
        if mode != "stale" and set(delta) != self.active:
            raise ValueError("delta keys must match the public active set")

        # Each site independently integrates out x_i.
        local = self.base.copy()
        y, info = [], []
        for i in range(self.n):
            hi = np.asarray(h[i], dtype=float)
            d = len(self.H[i])
            if hi.shape != (d,) or not np.isfinite(hi).all():
                raise ValueError("invalid local information vector")
            if mode != "stale" and i in self.active:
                Di, _ = _spd(delta[i], d)
                Pi = self.P[i] + Di
                local[i] = _factor(self.U[i], self.H[i], Pi, np.linalg.cholesky(Pi))
            C, T, _ = local[i]
            y.append(C @ hi)
            info.append(T.T @ hi)

        data = {}
        r, tri = self.r, self.tri

        def transmit(i, j, f, K):
            send_K = mode == "full" or (mode == "compressed" and self.changed[i, j])
            wire = np.concatenate((f, K[tri])) if send_K else f.copy()
            if bits is not None:
                wire = _round(wire, bits, bound)
            data[i, j] = wire
            # Decode exclusively from the wire and public cache.
            if not send_K:
                return wire[:r], self.static[i, j]
            received = np.empty((r, r))
            received[tri] = wire[r:]
            received[tri[1], tri[0]] = wire[r:]
            if bits is not None:
                vals, vecs = np.linalg.eigh(received)
                if vals[0] < 0.:
                    received = _sym((vecs * np.maximum(vals, 0.)) @ vecs.T)
            return wire[:r], received

        # First pass collects upward likelihoods. The order is rooted at 0
        # for scheduling only and does not depend on where updates occur.
        up, down = {}, {}
        for i in reversed(self.order[1:]):
            f, K = info[i].copy(), local[i][2].copy()
            for j in self.children[i]:
                fj, Kj = up[j]
                f += fj
                K += Kj
            up[i] = transmit(i, self.parent[i], f, K)

        means, covs = [None]*self.n, [None]*self.n
        fixed = (mode == "stale" or not self.active) and not (
            mode == "full" and bits is not None)
        for i in self.order:
            f, K = info[i], local[i][2]
            if i:
                fi, Ki = down[i]
                f, K = f + fi, K + Ki
            # Keep partial sums only at this site. Each child receives the
            # cavity excluding its own contribution, with no inverse subtraction.
            prefix = {}
            for j in self.children[i]:
                prefix[j] = (f, K)
                fj, Kj = up[j]
                f, K = f + fj, K + Kj
            # Add the latent prior once for this site's readout, never on wire.
            Z = self.static_cov if fixed else _sym(np.linalg.solve(self.eye + K, self.eye))
            C, T, _ = local[i]
            means[i] = y[i] + T @ (Z @ f)
            covs[i] = _sym(C + T @ Z @ T.T)
            sf, sK = np.zeros(r), np.zeros_like(self.eye)
            for j in reversed(self.children[i]):
                pf, pK = prefix[j]
                down[j] = transmit(i, j, pf + sf, pK + sK)
                fj, Kj = up[j]
                sf += fj
                sK += Kj
        return means, covs, data


def prepare(U, H, P, edges, active, bound=128.0):
    """Compile public metadata for zero-indexed sites and an undirected tree."""
    return _Plan(U, H, P, edges, active, bound)


def _test():
    """Tiny independent dense x-space reference. Never used in prepare/solve."""
    rng = np.random.default_rng(77820)

    def spd(d):
        A = rng.normal(size=(d, d))
        return A @ A.T + .3*np.eye(d)

    checked = 0
    for dims, tree in [([2], []), ([2, 1, 3, 2, 1], [(1, 0), (1, 2), (3, 1), (4, 3)])]:
        n = len(dims)
        offsets = np.cumsum([0] + dims)
        slices = [slice(offsets[i], offsets[i+1]) for i in range(n)]
        for r in (1, 3):
            U = [rng.normal(size=(d, r)) for d in dims]
            H = [rng.uniform(.2, 1.5, d) for d in dims]
            P = [spd(d) for d in dims]
            h = [rng.normal(size=d) for d in dims]
            stack = np.vstack(U)
            prior = np.diag(np.concatenate(H)) + stack @ stack.T
            for active in [set(), {n-1}, {0, n-1}, set(range(n))]:
                model = prepare(U, H, P, tree, active)
                delta = {i: spd(dims[i]) for i in active}
                for mode in ("compressed", "full", "stale"):
                    J = np.linalg.inv(prior)
                    for i, s in enumerate(slices):
                        J[s, s] += P[i]
                        if mode != "stale" and i in active:
                            J[s, s] += delta[i]
                    ref = np.linalg.inv(J)
                    m = ref @ np.concatenate(h)
                    means, covs, packets = model.solve(h, delta, mode)
                    np.testing.assert_allclose(np.concatenate(means), m, atol=1e-11, rtol=1e-11)
                    for i, s in enumerate(slices):
                        np.testing.assert_allclose(covs[i], ref[s, s], atol=1e-11, rtol=1e-11)
                    assert len(packets) == 2*(n-1)
                    for (i, j), packet in packets.items():
                        component = {i}
                        for _ in range(n):
                            for x, y in tree:
                                if {x, y} == {i, j}:
                                    continue
                                if x in component or y in component:
                                    component.update((x, y))
                        sent = mode == "full" or (mode == "compressed" and component & active)
                        assert len(packet) == r + (r*(r+1)//2 if sent else 0)
                    qm, qc, _ = model.solve(h, delta, mode, bits=40)
                    np.testing.assert_allclose(np.concatenate(qm), m, atol=1e-7, rtol=1e-7)
                    for i, s in enumerate(slices):
                        np.testing.assert_allclose(qc[i], ref[s, s], atol=1e-7, rtol=1e-7)
                    _, qc, low = model.solve(h, delta, mode, bits=3, bound=.25)
                    for c in qc:
                        np.linalg.cholesky(c)
                    for value in low.values():
                        assert np.max(np.abs(value)) <= .25
                    checked += 1
    print(f"Passed {checked} reference cases, each exact and at two quantization settings.")


if __name__ == "__main__":
    _test()
