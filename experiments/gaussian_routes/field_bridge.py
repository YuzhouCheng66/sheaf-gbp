"""Two fitted SARCOS regions. Protocol, task and limits in FIELD_BRIDGE.md.

DATA_ROOT must point to the project dataset directory. No download or cache.
Writes one JSON file in the caller's directory. No per-example records saved.
"""
from functools import lru_cache
from itertools import product
import json
from math import log, pi
import os
from pathlib import Path

import numpy as np

from real_data import load


SIZES = (3, 4)
N = sum(SIZES)
FRAMES = 120
HEADER = 16
WIDTHS = range(17)
CAPS = [("peak", f) for f in (18, 24, 30, 36, 48, 60)] + [
    ("total", f) for f in (240, 360)]
I = np.eye(3)
Q = np.arange(3)
SEED = 439512


def fit(train):
    """Regional isotropic PPCA. Rotate by CCA of standardized training scores."""
    params, scores = [], []
    start = 0
    for n in SIZES:
        x = train[:, start:start + 4*n]
        start += 4*n
        ev, vec = np.linalg.eigh(x.T @ x / len(x))
        noise = float(ev[:-3].mean())
        eig, basis = ev[-3:][::-1], vec[:, -3:][:, ::-1]
        assert 0 < noise < min(eig)
        scores.append((x @ basis) / np.sqrt(eig))
        params.append((noise, basis * np.sqrt(eig-noise)))
    left, rho, right_t = np.linalg.svd(scores[0].T @ scores[1] / len(train))
    assert rho.min() > 0 and rho.max() < 1 + 1e-8
    fitted = []
    for (v, w), rotation, n in zip(params, (left, right_t.T), SIZES):
        weights = (w @ rotation).reshape(n, 4, 3)
        # Possible precision changes from omitting any one kinematic reading.
        outer = np.einsum("ijl,ijm->ijlm", weights[:, :3], weights[:, :3])
        span = np.linalg.matrix_rank(outer.reshape(-1, 9))
        fitted.append(dict(noise=v, kin=weights[:, :3], torque=weights[:, 3],
                           span=int(span)))
    return fitted, rho


def measured(x, seed):
    """0/1/2 drop that kinematic coordinate. 3 observes all three."""
    rows = x.reshape(-1, N, 4)
    mask = np.random.default_rng(seed).integers(4, size=(len(x), N))
    keep = Q != mask[..., None]
    return dict(x=rows[:, :, :3] * keep, keep=keep, y=rows[:, :, 3],
                mask_counts=np.bincount(mask.ravel(), minlength=4).tolist())


def inputs(obs, fitted):
    start = 0
    result = []
    for n, model in zip(SIZES, fitted):
        sl = slice(start, start+n)
        start += n
        w = model["kin"]
        h = np.einsum("mij,ijk->mik", obs["x"][:, sl], w) / model["noise"]
        J = np.einsum("mij,ijk,ijl->mkl", obs["keep"][:, sl], w, w) / model["noise"]
        result.append(dict(h=h, J=J, y=obs["y"][:, sl], **model))
    return result


def context(pair, rho, rank):
    """Direct joint reference and Schur check. No torque input enters the solve."""
    corr = np.where(Q < rank, np.minimum(.95, rho), 0.)
    diag = np.diag(1 / (1-corr**2))
    cross = np.diag(corr / (1-corr**2))
    m = len(pair[0]["h"])
    J = np.empty((m, 6, 6))
    J[:, :3, 3:] = J[:, 3:, :3] = -cross
    h = []
    inv = []
    for i, obs in enumerate(pair):
        local = obs["J"] + diag
        J[:, 3*i:3*i+3, 3*i:3*i+3] = local
        h.append(obs["h"].sum(axis=1))
        inv.append(np.linalg.inv(local))
    true_cov = np.linalg.inv(J)
    true_mean = mv(true_cov, np.column_stack(h))
    result = []
    for i, obs in enumerate(pair):
        sl = slice(3*i, 3*i+3)
        K = diag + obs["J"] - cross @ inv[1-i] @ cross
        M = np.linalg.inv(K)
        g = h[i] + mv(inv[1-i], h[1-i]) @ cross
        mu = mv(M, g)
        err = max(float(np.max(abs(M-true_cov[:, sl, sl]))),
                  float(np.max(abs(mu-true_mean[:, sl]))))
        assert err < 1e-9 and np.linalg.eigvalsh(K).min() > 0
        result.append(dict(**obs, direct_error=err, K=K, M=true_cov[:, sl, sl],
                           mu=true_mean[:, sl], inv=inv[i], cross=cross,
                           send=mv(inv[i], h[i])))
    return result


def mv(A, b):
    return np.einsum("mij,mj->mi", A, b)


def scale(x):
    return np.maximum(1.e-12, np.max(abs(x.reshape(-1, 3)), axis=0))


def quant(x, r, bits):
    """Midpoints, including a public zero for a constant field."""
    if bits == 0:
        return np.zeros_like(x)
    levels = 1 << bits
    idx = np.clip(np.floor((x / r + 1) * (.5*levels)), 0, levels-1)
    return ((2*idx+1-levels)/levels) * r


def quantized_sources(model, ranges):
    """Local gateway keeps its own information vector unquantized."""
    return [[obs["h"][:, 0] + quant(obs["h"][:, 1:], r["h"], b).sum(axis=1)
             for b in WIDTHS] for obs, r in zip(model, ranges)]


def deliver(model, ranges, sources, b, w):
    msgs = [quant(mv(obs["inv"], z[b]), r["send"], w)
            for obs, r, z in zip(model, ranges, sources)]
    # cross has zeros outside the retained CCA coordinates. The two modes
    # therefore give identical answers for a given b,w,u.
    return [mv(obs["M"], z[b] + msg @ obs["cross"])
            for obs, z, msg in zip(model, sources, msgs[::-1])]


def fit_grid(model, ranges, rank):
    """Entire validation grid. Use precomputed quadratic forms for the losses."""
    sources = quantized_sources(model, ranges)
    tasks = []
    for obs in model:
        target = obs["y"][:, 1:]
        A = obs["torque"][1:]
        tasks.append((A.T @ A, target @ A, float((target**2).sum())))
    ws = WIDTHS if rank else (0,)
    levels = (1 << np.arange(17))[:, None, None]
    table = []
    for b, w in product(WIDTHS, ws):
        mu = deliver(model, ranges, sources, b, w)
        loss = np.zeros((17, 2))
        for i, (obs, r, g) in enumerate(zip(model, ranges, mu)):
            # Enumerate all 17 broadcast widths including zero at once.
            a = r["mu"]
            idx = np.clip(np.floor((g / a + 1) * (.5*levels)), 0, levels-1)
            down = (2*idx + 1-levels) * (a/levels)
            d, dg = down - obs["mu"], g - obs["mu"]
            loss[:, 0] += .5 * ((SIZES[i]-1)*np.einsum("umi,mij,umj->u", d, obs["K"], d)
                                 + np.einsum("mi,mij,mj", dg, obs["K"], dg))
            gram, rhs, offset = tasks[i]
            gateway = ((g @ obs["torque"][0] - obs["y"][:, 0])**2).sum()
            loss[:, 1] += (np.einsum("umi,ij,umj->u", down, gram, down)
                           - 2*np.einsum("umi,mi->u", down, rhs) + offset + gateway)
        loss /= N * len(model[0]["h"])
        assert np.isfinite(loss).all() and loss.min() >= 0
        table.extend((b, w, u, float(kl), float(mse))
                     for u, (kl, mse) in enumerate(loss))
    return table


def metrics(model, full, values):
    """Site-average errors. Compare both to own exact rank and rank-three target."""
    mse = nll = same = to_full = 0.
    per_joint = []
    for i, (obs, ref, (gate, others)) in enumerate(zip(model, full, values)):
        W = obs["torque"]
        pred = np.column_stack((gate @ W[0], others @ W[1:].T))
        var = obs["noise"] + np.einsum("ji,mik,jk->mj", W, obs["M"], W)
        e = (pred - obs["y"])**2
        per_joint.extend(e.mean(axis=0).tolist())
        mse += float(e.sum())
        nll += float((e/var + np.log(var) + log(2*pi)).sum())/2
        # KL(full rank posterior || predicted rank posterior).
        L = np.linalg.cholesky(ref["M"])
        ev = np.linalg.eigvalsh(L.swapaxes(1, 2) @ obs["K"] @ L) - 1
        to_full += SIZES[i]*float((ev-np.log1p(ev)).sum())/2
        for g, weight in ((gate, 1), (others, SIZES[i]-1)):
            d = g - obs["mu"]
            same += weight*float(np.einsum("mi,mij,mj", d, obs["K"], d))/2
            delta = g - ref["mu"]
            to_full += weight*float(np.einsum("mi,mij,mj", delta, obs["K"], delta))/2
    norm = N * len(model[0]["h"])
    return dict(kl=same/norm, kl_full=to_full/norm, mse=mse/norm, nll=nll/norm,
                joint_mse=per_joint)


def exact(model, full):
    return metrics(model, full, [(obs["mu"], obs["mu"]) for obs in model])


@lru_cache(None)
def packet(alphabet, frames):
    if alphabet == 1:
        return 0
    return 8 * (HEADER + ((alphabet**frames-1).bit_length()+7)//8)


@lru_cache(None)
def internal(n, packed, combined, b, u, raw=False):
    """Return directed bits per block, one record per physical arc."""
    loads = {}
    frames = FRAMES//n if packed else FRAMES
    domain = N if combined else n
    for center in (range(n) if packed else (0,)):
        # Root the star at 0 independently of its center. The center sends
        # all n-1 non-gateway stations' contributions when center != 0.
        edges = ([(center, 0, n-1)] if center else [])
        edges += [(i, center, 1) for i in range(1, n) if i != center]
        assert len(edges) == n-1
        for child, parent, k in edges:
            if raw:
                up, down = raw_base(b)**k, raw_base(b)**(domain-k)
            else:
                up = 4**k * (1 + k*((1 << b)-1))**3
                down = 4**(domain-k) * (1 << (3*u))
            for edge, H in (((child, parent), up), ((parent, child), down)):
                loads[edge] = loads.get(edge, 0) + packet(H, frames)
    assert len(loads) == (n*(n-1) if packed else 2*(n-1))
    return tuple((a, b, v) for (a, b), v in sorted(loads.items()))


def raw_base(b):
    # One mode keeps 3 coordinates and the other three modes keep 2.
    return (1 << (3*b)) + 3*(1 << (2*b))


def cost(rank, packed, project, b, w, u, raw=False, trace=False):
    connected = raw or rank > 0
    links = []
    for i, n in enumerate(SIZES):
        shift = i*SIZES[0]
        links.extend((a+shift, c+shift, size) for a, c, size in
                     internal(n, packed, connected, b, u, raw))
        if connected:
            size = raw_base(b)**n if raw else 4**n * (1 << (w*(rank if project else 3)))
            links.append((shift, SIZES[0]-shift, packet(size, FRAMES)))
    assert len(links) == len(set((i, j) for i, j, _ in links))
    peak, total = max(z for _, _, z in links), sum(z for _, _, z in links)
    if trace:
        return dict(peak=peak/FRAMES, total=total/FRAMES, links=links)
    return peak, total


def select(table, prices, axis, value, objective):
    idx = 0 if axis == "peak" else 1
    candidates = (i for i, p in enumerate(prices) if p[idx] <= FRAMES*value)
    return min(candidates, key=lambda i: (table[i][3+objective], prices[i][1],
                                         prices[i][0], table[i][:3]))


def policies(rank, val, test, full):
    ranges = [dict(h=scale(obs["h"][:, 1:]), send=scale(obs["send"]), mu=scale(obs["mu"]))
              for obs in val]
    grid = fit_grid(val, ranges, rank)
    sources = quantized_sources(test, ranges)
    val_sources = quantized_sources(val, ranges)
    used = {}

    def assess(row):
        b, w, u, kl, mse = row
        key = f"{b},{w},{u}"
        if key not in used:
            g = deliver(val, ranges, val_sources, b, w)
            values = [(x, quant(x, r["mu"], u)) for x, r in zip(g, ranges)]
            check = metrics(val, val, values)
            assert abs(check["kl"]-kl) < 1.e-9 and abs(check["mse"]-mse) < 1.e-9
            g = deliver(test, ranges, sources, b, w)
            values = [(x, quant(x, r["mu"], u)) for x, r in zip(g, ranges)]
            clips = []
            for obs, r, z, x in zip(test, ranges, sources, g):
                a = mv(obs["inv"], z[b])[:, :rank]
                clips.append([int((abs(obs["h"][:, 1:]) > r["h"]).sum()) if b else 0,
                              int((abs(a) > r["send"][:rank]).sum()) if w else 0,
                              int((abs(x) > r["mu"]).sum()) if u else 0])
            used[key] = dict(test=metrics(test, full, values), clips=clips)
        return key

    rows = []
    for packed, project in product((False, True), repeat=2):
        if not rank and not project:
            continue
        prices = [cost(rank, packed, project, *row[:3]) for row in grid]
        for (axis, limit), objective in product(CAPS, (0, 1)):
            i = select(grid, prices, axis, limit, objective)
            row = grid[i]
            prices_out = cost(rank, packed, project, *row[:3], trace=True)
            assert prices_out[axis] <= limit
            rows.append(dict(packed=packed, project=project, axis=axis, limit=limit,
                             objective=("kl", "mse")[objective], grid_row=i,
                             evaluation=assess(row), **prices_out))
    return dict(rank=rank, validation_grid=grid, selected=rows, evaluations=used,
                ranges=[{k: v.tolist() for k, v in x.items()} for x in ranges])


def ridge(train, val, test):
    """Real prediction controls. Own-site features never require network use."""
    def design(data, sites, x=None):
        v = data["x"] if x is None else x
        return np.column_stack((v[:, sites].reshape(len(v), -1),
                                data["keep"][:, sites].reshape(len(v), -1),
                                np.ones(len(v))))

    def fit_one(sites, target):
        a = design(train, sites)
        b = design(val, sites)
        penalty = np.eye(a.shape[1])
        penalty[-1, -1] = 0
        G = a.T @ a / len(a)
        rhs = a.T @ train["y"][:, target] / len(a)
        fits = []
        for reg in (1.e-6, 1.e-4, .01, .1, 1.):
            coef = np.linalg.solve(G + reg*penalty, rhs)
            loss = float(np.mean((b @ coef - val["y"][:, target])**2))
            fits.append((loss, reg, coef))
        return min(fits, key=lambda x: x[:2])

    own = [fit_one([i], i) for i in range(N)]
    all_sites = list(range(N))
    _, reg, coef = fit_one(all_sites, all_sites)
    local = np.column_stack([design(test, [i]) @ own[i][2] for i in all_sites])
    central = design(test, all_sites) @ coef
    ranges = scale(val["x"])

    def value(data, b):
        z = quant(data["x"], ranges, b)*data["keep"]
        # Apply the centralized regression to recovered remote measurements.
        # Keep each receiving joint's own measurements at original precision.
        pred = design(data, all_sites, z) @ coef
        for i in all_sites:
            pred[:, i] += (data["x"][:, i]-z[:, i]) @ coef[3*i:3*i+3, i]
        return float(np.mean((pred-data["y"])**2))

    grid = [value(val, b) for b in WIDTHS]
    prices, rows = {}, []
    for packed in (False, True):
        prices[packed] = [cost(3, packed, False, b, 0, 0, raw=True) for b in WIDTHS]
        for axis, limit in CAPS:
            idx = int(axis == "total")
            b = min((k for k, p in enumerate(prices[packed]) if p[idx] <= FRAMES*limit),
                    key=lambda k: (grid[k], k))
            rows.append(dict(packed=packed, axis=axis, limit=limit, b=b, mse=value(test, b),
                             **cost(3, packed, False, b, 0, 0, raw=True, trace=True)))
    return dict(local_mse=float(np.mean((local-test["y"])**2)),
                central_mse=float(np.mean((central-test["y"])**2)),
                local_lambda=[x[1] for x in own], central_lambda=reg,
                validation_mse=grid, raw=rows, ranges=ranges.tolist())


def run(fold):
    train, va, te, meta = load("sarcos", os.environ["DATA_ROOT"], fold)
    fitted, rho = fit(train)
    obs = [measured(x, SEED + 10*fold+i) for i, x in enumerate((train, va, te))]
    baseline = ridge(*obs)
    val, test = [inputs(x, fitted) for x in obs[1:]]
    full_val, full_test = [context(x, rho, 3) for x in (val, test)]
    cases = []
    for s in range(4):
        vm, tm = [context(x, rho, s) for x in (val, test)]
        case = policies(s, vm, tm, full_test)
        case.update(validation_exact=exact(vm, full_val), test_exact=exact(tm, full_test),
                    max_schur_error=max(x["direct_error"] for x in vm+tm))
        cases.append(case)
        print("fold", fold, "rank", s, "test exact", case["test_exact"]["mse"], flush=True)
    chosen = min(range(4), key=lambda s: cases[s]["validation_exact"]["mse"])
    chosen_coupled = min(range(1, 4), key=lambda s: cases[s]["validation_exact"]["mse"])
    return dict(fold=fold, metadata=meta, cca=rho.tolist(), noise=[x["noise"] for x in fitted],
                precision_span=[x["span"] for x in fitted], selected_rank=chosen,
                selected_coupled_rank=chosen_coupled, ridge=baseline, cases=cases,
                mask_counts=[x["mask_counts"] for x in obs])


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    report = dict(frames=FRAMES, header=HEADER, sites=SIZES, seed=SEED,
                  results=[run(0), run(1)])
    Path("field_bridge.json").write_text(json.dumps(report, allow_nan=False)+"\n")
