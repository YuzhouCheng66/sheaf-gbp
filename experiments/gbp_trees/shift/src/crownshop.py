"""Offline nested disclosures on AgentRM WebShop, run from the relay directory.

Input trees are parsed as JSON only. All reported statistics use the task as the
unit. This file never imports upstream code or emits messages or action strings.
"""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"
import csv
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
from time import perf_counter

import numpy as np
from scipy.stats import t as student
from sklearn.ensemble import HistGradientBoostingRegressor


SRC = Path("private/crown/shop")
OUT = Path("results/shift")
ROT = 16
LABELS = ("reward", "unit")
PRE = ("idx", "split", "status", "nodes", "leaves", "completed", "terminal_missing",
       "range_error", "backup_checked", "backup_mismatch", "instruction_seen")
SCORE = ("profile", "outcome", "budget", "idx", "method", "leaves", "targets",
         "masks", "reads", "loss", "raw", "mae", "utility", "regret", "oracle")
COST = ("profile", "outcome", "budget", "method", "fit_trees", "cal_trees",
        "test_trees", "reads", "setup_s", "batch_us_per_mask", "cache_bytes_per_mask",
        "choice", "prior", "persistence", "moment_fit_s", "shared_panel_s",
        "shared_features_s", "shared_input_s")
DIAG = ("profile", "idx", "budget", "cal_scale", "model_gap", "model_gap_clipped",
        "actual_cross", "actual_energy", "orthogonality", "pattern_mass_gap")
PAIR = ("profile", "outcome", "budget", "method", "control", "tasks", "estimate",
        "low", "high", "positive", "negative", "ties", "family")


def write(name, fields, rows):
    final = OUT / ("crown-shop" + name + ".csv")
    with final.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(name, len(rows), flush=True)


def digest(s):
    return sha256(s.encode("utf-8")).digest()


def rng(seed, path):
    return np.random.default_rng(int.from_bytes(digest(seed + "/" + path)[:8], "little"))


def need(condition):
    if not condition:
        raise ValueError("invalid structure")


def instruction(data, root):
    """Optional prompt check restricted to the initial user instruction."""
    msgs = data.get("messages", [])
    ref = root.get("y")
    if not isinstance(ref, dict):
        return None
    for idx in reversed(ref.get("$messages", [])):
        if not isinstance(idx, int) or not (0 <= idx < len(msgs)):
            continue
        entry = msgs[idx]
        if not isinstance(entry, dict) or entry.get("role") != "user":
            continue
        txt = str(entry.get("content", "")).casefold()
        parts = re.split(r"\binstruction\s*[:：]", txt)
        if len(parts) > 1:
            prompt = " ".join(parts[-1].split("[search]")[0].split())
            if len(prompt) >= 20:
                return digest(prompt)
    return None


class Tree:
    def __init__(self, meta, data, audit):
        self.idx = int(meta["idx"])
        self.path = meta["path"]
        self.split = meta["split"]
        self.sha = meta["sha256"].strip().lower()
        need(data["format"] == "agentrm-tree-v1")
        nodes = {int(z["id"]): z["attributes"] for z in data["nodes"]}
        n = len(nodes)
        need(n == len(data["nodes"]) and n > 0)
        root = int(data["root_id"])
        need(nodes[root]["parent"] is None)
        self.prompt = instruction(data, nodes[root])
        audit.update(nodes=n, instruction_seen=int(self.prompt is not None))
        order = [root]
        oi = {root: 0}
        up = [-1]
        dep = [0]
        deg = []
        leaves, values = [], []
        for k, i in enumerate(order):
            row = nodes[i]
            cs = row["children"]
            need(isinstance(cs, dict))
            deg.append(len(cs))
            for link in cs.values():
                j = int(link["$node"])
                need(j not in oi and int(nodes[j]["parent"]["$node"]) == i)
                oi[j] = len(order)
                order.append(j)
                up.append(k)
                dep.append(dep[k] + 1)
            if cs:
                continue
            audit["leaves"] += 1
            if row.get("reflection") != "<end>" or row.get("V") is None:
                audit["terminal_missing"] += 1
                continue
            value = float(row["V"])
            if not np.isfinite(value) or not 0. <= value <= 1.:
                audit["range_error"] += 1
                continue
            backs = row.get("backprop_reward_list")
            if isinstance(backs, list) and len(backs):
                audit["backup_checked"] += 1
                try:
                    match = all(abs(float(q) - value) <= 1.e-7 for q in backs)
                except (TypeError, ValueError):
                    match = False
                audit["backup_mismatch"] += int(not match)
            leaves.append(k)
            values.append(value)
        need(len(order) == n)
        self.n = n
        self.up = up
        self.depth = dep
        self.degree = np.asarray(deg)
        self.leaves = np.asarray(leaves, dtype=int)
        self.y = np.asarray(values)
        self.m = len(leaves)
        audit["completed"] = self.m

    def geometry(self):
        if hasattr(self, "dist"):
            return
        # Count common vertices of two root paths to find LCA depth.
        paths = np.zeros((self.m, self.n), dtype=np.int32)
        for i, v in enumerate(self.leaves):
            while v >= 0:
                paths[i, v] = 1
                v = self.up[v]
        self.lca = paths @ paths.T - 1
        h = np.asarray(self.depth)[self.leaves]
        self.dist = h[:, None] + h[None, :] - 2 * self.lca
        need(np.all(np.diag(self.dist) == 0) and np.all(h > 0))
        self.ldep = h
        count = paths.sum(0)
        cols = [h, np.full(self.m, self.n), np.full(self.m, self.m),
                np.full(self.m, self.degree[0]), paths @ (self.degree > 1).astype(int),
                self.dist.sum(1) / (self.m - 1),
                (self.dist + np.eye(self.m) * 1.e8).min(1)]
        ancestor = self.leaves.copy()
        for _ in range(3):
            ancestor = np.maximum(0, np.asarray(self.up)[ancestor])
            cols.extend([self.degree[ancestor], count[ancestor]])
        self.features = np.column_stack(cols).astype(float)


def ingest():
    with (SRC / "index.csv").open(encoding="utf-8-sig", newline="") as f:
        meta = list(csv.DictReader(f))
    need(len({int(z["idx"]) for z in meta}) == len(meta))
    need(len({z["path"] for z in meta}) == len(meta))
    rows, trees = [], []
    for item in sorted(meta, key=lambda z: int(z["idx"])):
        idx, split = int(item["idx"]), item["split"]
        need(split in ("train", "test"))
        need(item["path"].startswith("trees/webshop/" + split + "/"))
        audit = dict.fromkeys(PRE, 0)
        audit.update(idx=idx, split=split, status="missing")
        rows.append(audit)
        if int(item["ok"]) != 1:
            continue
        file = SRC / (str(idx) + ".json")
        if not file.is_file():
            continue
        blob = file.read_bytes()
        if sha256(blob).hexdigest() != item["sha256"].strip().lower():
            audit["status"] = "hash_error"
            continue
        try:
            tr = Tree(item, json.loads(blob), audit)
        except (TypeError, KeyError, ValueError, IndexError, AttributeError, OverflowError):
            audit["status"] = "invalid"
            continue
        audit["status"] = "kept"
        trees.append((tr, audit))
    test_sha = {tr.sha for tr, _ in trees if tr.split == "test"}
    test_instr = {tr.prompt for tr, _ in trees if tr.split == "test" and tr.prompt}
    seen = set()
    keep = []
    for tr, audit in trees:
        if (tr.split, tr.sha) in seen:
            audit["status"] = "same_bytes"
        elif tr.split == "train" and tr.sha in test_sha:
            audit["status"] = "test_bytes"
        elif tr.split == "train" and tr.prompt in test_instr:
            audit["status"] = "test_prompt"
        else:
            keep.append(tr)
        seen.add((tr.split, tr.sha))
    print("status", Counter(z["status"] for z in rows), flush=True)
    return rows, keep


def labels(x, kind):
    return (x >= 1. - 1.e-9).astype(float) if kind == "unit" else x


def moments(train, kind):
    # Equal mass to each tree, equal mass to each unordered pair inside a tree.
    mean = (.5 + sum(labels(t.y, kind).mean() for t in train)) / (len(train) + 1)
    variance = (mean * (1 - mean) if kind == "unit" else
                np.mean([np.mean((t.y - mean) ** 2) for t in train]))
    L = 1 + max(int(t.dist.max()) for t in train)
    den = np.zeros(L)
    num = np.zeros(L)
    for t in train:
        v = labels(t.y, kind) - mean
        i, j = np.triu_indices(t.m, 1)
        dis = t.dist[i, j]
        den += np.bincount(dis, minlength=L) / len(i)
        num += np.bincount(dis, weights=v[i] * v[j], minlength=L) / len(i)
    grid = np.linspace(.02, .995, 196)
    fitted = variance * grid[:, None] ** np.arange(L)
    error = (fitted ** 2 @ den - 2 * fitted @ num)
    return float(mean), float(grid[error.argmin()])


class Panel:
    """All arrays have (tree x mask) as their leading dimension."""
    def __init__(self, ts, profile, h, k):
        self.ts, self.h, self.k = ts, h, k
        self.masks = []
        self.ds, self.lcas, self.depths, self.fa = [], [], [], []
        self.v, self.shuffled = [], []
        for tr in ts:
            gen = rng("crown-shop-select-" + profile, tr.path)
            g2 = rng("crown-shop-place-" + profile + str(k), tr.path)
            i = np.stack([gen.permutation(tr.m)[:h+k] for _ in range(ROT)])
            j = np.stack([g2.permutation(r) for r in i])
            self.masks.append(i)
            self.ds.append(tr.dist[i[:, :, None], i[:, None, :]])
            self.shuffled.append(tr.dist[j[:, :, None], j[:, None, :]])
            self.lcas.append(tr.lca[i[:, :h, None], i[:, None, h:]])
            self.depths.append(tr.ldep[i[:, h:]])
            self.fa.append(tr.features[i[:, :h]])
            self.v.append(tr.y[i])
        for name in ("ds", "lcas", "depths", "fa", "v", "shuffled"):
            setattr(self, name, np.concatenate(getattr(self, name), 0))
        self.d = self.ds[:, :h, h:]


def kernel(ds, h, rho, lam=0.):
    # One solve per probe mask gives every target's matched affine weights.
    a = rho ** ds[:, h:, h:]
    if lam > 0:
        a += lam * np.eye(a.shape[-1])[None]
    return np.linalg.solve(a, rho ** ds[:, h:, :h]).transpose(0, 2, 1)


def affinity(W, x, mean):
    return mean + np.einsum("nhk,nk->nh", W, x - mean)


def btable(tr, role, h, obs, mean, rho):
    # For each pattern, column zero holds its likelihood. The next h columns
    # also require the corresponding target to be one. Only branch points,
    # selected leaves and the root need active messages.
    leaf = [int(tr.leaves[i]) for i in role]
    count = {}
    for v in leaf:
        while v > 0:
            u = tr.up[v]
            count.setdefault(u, set()).add(v)
            v = u
    active = set(leaf) | {i for i, children in count.items() if len(children) > 1} | {0}
    messages = {}
    shape = (2, len(obs), h + 1)
    for j, v in enumerate(leaf):
        a = np.ones(shape)
        if j < h:
            a[0, :, j+1] = 0.
        else:
            a[1] = obs[:, j-h, None]
            a[0] = 1. - a[1]
        messages[v] = a
    for v in sorted(active, reverse=True):
        a = messages[v]
        if v == 0:
            likelihood = (1.-mean)*a[0] + mean*a[1]
            p = likelihood[:, 0]
            need(p.min() > 0.)
            return p, likelihood[:, 1:] / p[:, None]
        u = tr.up[v]
        while u not in active:
            u = tr.up[u]
        r = rho ** (tr.depth[v] - tr.depth[u])
        term = r * a + (1.-r)*((1.-mean)*a[0] + mean*a[1])
        if u in messages:
            messages[u] *= term
        else:
            messages[u] = term
    raise ValueError("root missing")


def tables(panel, begin, mean, rho, W):
    h, k = panel.h, panel.k
    bits = (1 << np.arange(k))
    obs = ((np.arange(1 << k)[:, None] & bits) > 0).astype(float)
    data = [btable(t, role, h, obs, mean, rho)
            for t, masks in zip(panel.ts[begin:], panel.masks[begin:]) for role in masks]
    p = np.stack([z[0] for z in data])
    U = np.stack([z[1] for z in data])
    G = mean + np.einsum("nhk,pk->nph", W[ROT * begin:], obs - mean)
    f = U - G
    gram = np.einsum("np,nph,pk->nhk", p, f, np.c_[np.ones(len(obs)), obs])
    orth = abs(gram).max((1, 2))
    gap = abs(p.sum(1) - 1.)
    assert max(gap.max(), orth.max()) < 1.e-8
    if k == 1:
        assert abs(f).max() < 1.e-8
    loss = np.sum((f**2).mean(2)*p, axis=1)
    clipped = np.sum(np.square(U-G.clip(0., 1.)).mean(2)*p, axis=1)
    return U, np.stack([loss, clipped, orth, gap], 1)


def lookup(U, x):
    keys = x.astype(np.int32) @ (1 << np.arange(x.shape[1]))
    return U[np.arange(len(U)), keys]


def weights(a):
    return a / a.sum(2, keepdims=True)


def features(panel, x):
    h, k = panel.h, panel.k
    d = panel.d
    loc = panel.lcas
    nearest = weights(d == d.min(2, keepdims=True))
    ancestor = weights(loc == loc.max(2, keepdims=True))
    px = np.broadcast_to(x[:, None, :], d.shape)
    depth = np.broadcast_to(panel.depths[:, None, :], d.shape)
    ix = np.argsort(d, axis=2, kind="stable")
    ordered = [np.take_along_axis(a, ix, axis=2) for a in (px, d, depth, loc)]
    summaries = [d.min(2), d.max(2), d.mean(2), loc.max(2), px.mean(2), px.std(2),
                 px.min(2), px.max(2), (nearest*px).sum(2), (ancestor*px).sum(2),
                 (weights(1./d)*px).sum(2)]
    full = np.concatenate([panel.fa, *ordered, np.stack(summaries, axis=-1)], 2)
    return nearest, ancestor, full


def scale(cal, target, fallback):
    diff = cal - fallback
    denom = np.square(diff).sum()
    return float(np.clip((diff * (target - fallback)).sum() / denom, 0., 1.)) if denom > 1.e-14 else 0.


def timed(fn, reps=3):
    times = []
    for _ in range(reps):
        t = perf_counter()
        val = fn()
        times.append(perf_counter()-t)
    return val, float(np.median(times))


def run(panel, kind, nf, nc, moment, profile, elapsed, rows, perf, diag):
    h, k = panel.h, panel.k
    mean, rho, fit_s = moment
    F = nf*ROT
    B = (nf+nc)*ROT
    C = slice(F, B)
    test = panel.ts[nf+nc:]
    split = labels(panel.v, kind)
    x = split[:, h:]
    y = split[:, :h]
    z, truth = x[B:], y[B:]
    n = len(test)
    start = perf_counter()
    near, anc, full = features(panel, x)
    feature_s = perf_counter()-start
    def pack(method, fn, setup=0., cache="", choice="", reads=k, repeats=3):
        pred, dt = timed(fn, repeats)
        assert pred.shape == truth.shape and np.isfinite(pred).all()
        forecast = pred.clip(0., 1.)
        ties = (forecast >= forecast.max(1, keepdims=True)-1.e-12)
        val = (ties*truth).sum(1)/ties.sum(1)
        best = truth.max(1)
        a = np.stack([np.square(forecast-truth).mean(1), np.square(pred-truth).mean(1),
                      abs(forecast-truth).mean(1), val, best-val, best], 1)
        v = a.reshape(n, ROT, -1).mean(1)
        for tr, vals in zip(test, v):
            rows.append(dict(zip(SCORE, (profile, kind, k, tr.idx, method, tr.m,
                                         h, ROT, reads, *vals))))
        cost = (profile, kind, k, method, nf, nc, n, reads, setup,
                dt*1.e6/len(z), cache, choice, mean, rho, fit_s,
                elapsed[0], feature_s, elapsed[1])
        assert len(COST)==len(cost)
        perf.append(dict(zip(COST, cost)))
        return forecast

    pack("prior", lambda: np.full_like(truth, mean), reads=0)
    pack("mean", lambda: np.repeat(z.mean(1, keepdims=True), h, axis=1))
    for method, weights0 in (("mean_shrink", np.full_like(near, 1./k)),
                             ("nearest", near), ("ancestor", anc)):
        t = perf_counter()
        W = weights0[B:]
        a = (1. if method == "nearest" else
             scale(affinity(weights0[C], x[C], mean), y[C], mean))
        pack(method, lambda: mean+a*(affinity(W, z, mean)-mean),
             perf_counter()-t, W[0].nbytes, a)

    t = perf_counter()
    Wg = kernel(panel.ds, h, rho)
    Wt = Wg[B:]
    gauss = pack("gauss", lambda: affinity(Wt, z, mean), perf_counter()-t,
                 Wt[0].nbytes, rho)
    t = perf_counter()
    shuffle = kernel(panel.shuffled[B:], h, rho)
    pack("permutation", lambda: affinity(shuffle, z, mean), perf_counter()-t,
         shuffle[0].nbytes, rho)

    t = perf_counter()
    options = [(a, l) for a in (.4, .65, .85, .95) for l in (.01, .1, 1., 10.)]
    def risk(pair):
        w = kernel(panel.ds[C], h, *pair)
        return np.square(affinity(w, x[C], mean).clip(0., 1.)-y[C]).mean()
    pick = min(options, key=risk)
    kr = kernel(panel.ds[B:], h, *pick)
    pack("kernel", lambda: affinity(kr, z, mean), perf_counter()-t, kr[0].nbytes,
         "rho={} ridge={}".format(*pick))

    if kind == "unit":
        t = perf_counter()
        U, diagnostics = tables(panel, nf, mean, rho, Wg)
        dt = perf_counter() - t
        Ut = U[nc*ROT:]
        binary = pack("binary", lambda: lookup(Ut, z), dt, Ut[0].nbytes, rho)
        t = perf_counter()
        gcal = affinity(Wg[C], x[C], mean).clip(0., 1.)
        bcal = lookup(U[:nc*ROT], x[C])
        a = scale(bcal, y[C], gcal)
        def mix():
            g = affinity(Wt, z, mean).clip(0., 1.)
            return g + a*(lookup(Ut, z)-g)
        pack("blend", mix, dt+perf_counter()-t, Wt[0].nbytes+Ut[0].nbytes+8, a)
        diff = binary-gauss
        H = (diff**2).mean(1).reshape(n, ROT).mean(1)
        S = ((truth-gauss)*diff).mean(1).reshape(n, ROT).mean(1)
        D = diagnostics[nc*ROT:].reshape(n, ROT, -1)
        for ii, tr in enumerate(test):
            vals = (profile, tr.idx, k, a, D[ii,:,0].mean(), D[ii,:,1].mean(),
                    S[ii], H[ii], D[ii,:,2].max(), D[ii,:,3].max())
            diag.append(dict(zip(DIAG, vals)))

    # The topology arm does not read probe labels. The historical shape can
    # itself encode information about outcomes due to search selection.
    for name, A in [("topology", panel.fa), ("boost", full)]:
        t = perf_counter()
        X = np.ascontiguousarray(A.reshape(len(A)*h, -1))
        va = X[F*h:B*h]
        vt = X[B*h:]
        losses = []
        candidates = []
        for rounds in [20, 80]:
            model = HistGradientBoostingRegressor(
                learning_rate=.07, max_iter=rounds, max_depth=5, l2_regularization=2.,
                min_samples_leaf=max(20, ROT*h), early_stopping=False, random_state=85172)
            model.fit(X[:F*h], y[:F].ravel())
            yhat = model.predict(va).reshape(nc*ROT, h).clip(0., 1.)
            losses.append(np.square(yhat-y[C]).mean())
            candidates.append(model)
        best = candidates[int(np.argmin(losses))]
        pack(name, lambda: best.predict(vt).reshape(n*ROT, h), perf_counter()-t,
             choice=best.max_iter, reads=0 if name=="topology" else k)


def paired(rows):
    data = {}
    for r in rows:
        if r["profile"] == "main" and r["budget"] == 4:
            data.setdefault((r["outcome"], r["method"]), {})[r["idx"]] = r["loss"]
    if not data:
        return []
    tests = []
    contrasts = [("unit", "binary", "gauss"), ("unit", "blend", "gauss")]
    contrasts.extend((kind, "gauss", baseline) for kind in LABELS
                     for baseline in ("permutation", "boost"))
    for outcome, method, base in contrasts:
        a, b = data[outcome, method], data[outcome, base]
        assert a.keys() == b.keys()
        d = np.asarray([b[i]-a[i] for i in sorted(a)])
        m, n, family = d.mean(), len(d), len(contrasts)
        lo = hi = ""
        if n > 1:
            width = student.ppf(1.-.025/family, n-1) * d.std(ddof=1) / np.sqrt(n)
            lo, hi = m-width, m+width
        tests.append(dict(zip(PAIR, ("main", outcome, 4, method, base, n, m,
                                     lo, hi, int((d>0).sum()), int((d<0).sum()),
                                     int((d==0).sum()), family))))
    return tests


def main():
    if not __debug__:
        raise RuntimeError("Assertions required")
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = perf_counter()
    audit, keep = ingest()
    for t in keep:
        if t.m >= 4:
            t.geometry()
    input_s = perf_counter() - t0
    write("audit", PRE, audit)
    rows, perf, diag, sets = [], [], [], []
    for profile, h, budgets in [("main", 4, (1, 2, 4)), ("coverage", 2, (1, 2))]:
        train = [t for t in keep if t.m >= 2*h and t.split=="train"]
        train.sort(key=lambda t: digest("crown-shop-cal/" + t.path))
        test = [t for t in keep if t.m >= 2*h and t.split=="test"]
        nc = max(1, len(train)//5) if len(train) > 1 else 0
        cal, fit = train[:nc], train[nc:]
        print(profile, "fit/cal/test", len(fit), nc, len(test), flush=True)
        for name, records in [("fit", fit), ("cal", cal), ("test", test)]:
            sets.extend(dict(profile=profile, idx=t.idx, split=name,
                             completed=t.m) for t in records)
        if not fit or not test or not cal:
            continue
        settings = {}
        for kind in LABELS:
            start = perf_counter()
            p, rho = moments(fit, kind)
            settings[kind] = (p, rho, perf_counter()-start)
        for k in budgets:
            start = perf_counter()
            panel = Panel(fit+cal+test, profile, h, k)
            elapsed = (perf_counter()-start, input_s)
            for kind in LABELS:
                run(panel, kind, len(fit), nc, settings[kind], profile, elapsed,
                    rows, perf, diag)
            print(profile, k, "elapsed", round(perf_counter()-t0, 2), flush=True)
    write("sets", ("profile","idx","split","completed"), sets)
    write("score", SCORE, rows)
    write("time", COST, perf)
    write("model", DIAG, diag)
    write("pairs", PAIR, paired(rows))
    print("shop completed", round(perf_counter()-t0, 2), flush=True)


if __name__ == "__main__":
    main()
