"""Independent audit of the released numerical retrieval panels.

Run from relay/ with python3 -B code/verify_rank.py. No model, text, private
predictions, project imports or network are used. The boundary of the replay
is the released logits, labels, per-question measurements, Beam hit counts,
target disagreement bits and auxiliary annotations. The original ID mapping,
feature extraction, training, duration of clocks and second-hop logits are
outside that boundary. We check the fixed target mask and exact sampling law,
without simulating the other 4,999 target masks.
"""
import csv
import hashlib
import json
import math
import os
from collections import Counter, defaultdict
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
from scipy.special import bdtr

if not __debug__:
    raise RuntimeError("Run without -O")

ROOT = Path("results")
BASE = ("doc", "pair", "full", "edge", "cover", "linear")
GRAPH = ("bmfast", "title", "expand", "ppr", "laplace")
BEAM = "beam_archive"
N = {"dev": 1500, "test": 1536, "confirm": 1536, "target": 2600}
PAIRS = np.column_stack(np.triu_indices(10, k=1))
A = np.eye(10, dtype=np.int64)[PAIRS].sum(axis=1)
INDEX = {tuple(uv): i for i, uv in enumerate(PAIRS)}
assert np.array_equal(A.T @ A, 8 * np.eye(10) + 1)


def archive(name):
    with np.load(ROOT / (name + ".npz"), allow_pickle=False) as f:
        return {key: f[key] for key in f}


def meta(name):
    return json.loads((ROOT / (name + ".json")).read_text())


def rows(name):
    with (ROOT / (name + ".csv")).open(newline="") as f:
        yield from csv.DictReader(f)


def keyed(name, *fields):
    table = {}
    for row in rows(name):
        key = tuple(row[f] for f in fields)
        assert key not in table, (name, key)
        table[key] = row
    return table


def check(row, **expected):
    for key, value in expected.items():
        obs = row[key]
        if isinstance(value, str):
            ok = obs == value
        elif isinstance(value, (int, np.integer)):
            ok = int(obs) == value and float(obs) == value
        elif math.isnan(value):
            ok = math.isnan(float(obs))
        else:
            ok = math.isclose(float(obs), value, rel_tol=2e-10,
                              abs_tol=0 if key == "p" else 1e-11)
        assert ok, (key, obs, value, row)


def equal(a, b, tag):
    np.testing.assert_array_equal(a, b, err_msg=str(tag))


def ci(seed, columns):
    """Joint query bootstrap in blocks. Share weights across all contrasts."""
    effects = np.column_stack(list(columns.values())).astype(float)
    n = len(effects)
    gen = np.random.Generator(np.random.PCG64(seed))
    result = np.empty((5000, effects.shape[1]))
    for start in range(0, 5000, 100):
        w = gen.multinomial(n, np.repeat(1 / n, n), size=100)
        result[start:start+100] = (w @ effects) / n
    bounds = np.quantile(result, [.025, .975], axis=0)
    return {key: (effects[:, j].mean(), *bounds[:, j])
            for j, key in enumerate(columns)}


def decisions(z):
    """Stable lexicographic ranking, independent of array sorting routines."""
    assert z.ndim == 2 and z.shape[1] in (10, 45) and np.isfinite(z).all()
    rank = np.array([sorted(range(len(v)), key=v.__getitem__, reverse=True) for v in z])
    kth = 2 if z.shape[1] == 10 else 1
    pair = np.sort(rank[:, :2], axis=1) if kth == 2 else PAIRS[rank[:, 0]]
    first, second = rank[:, kth-1:kth+1].T
    margin = z[np.arange(len(z)), first] - z[np.arange(len(z)), second]
    return pair, margin


def membership(uv):
    assert uv.dtype.kind in "iu" and uv.ndim == 2 and uv.shape[1] == 2
    assert ((uv[:, 0] >= 0) & (uv[:, 0] < uv[:, 1]) & (uv[:, 1] < 10)).all()
    return np.eye(10, dtype=np.int64)[uv].sum(axis=1)


class Panel:
    def __init__(self, split):
        self.s, self.n = split, N[split]
        pre = split + "-"
        labels = archive(pre + "labels")
        self.gold, bridge = labels["gold"], labels["bridge"]
        self.G = membership(self.gold)
        assert len(self.G) == self.n and bridge.shape == (self.n,) and bridge.dtype == bool
        self.groups = dict(all=np.ones(self.n, bool), bridge=bridge,
                           comparison=~bridge, reader=np.arange(self.n) < 384)
        self.pred, self.clock, self.tok, self.scores = {}, {}, {}, {}
        self.hits, self.m, self.ok = {}, {}, {}
        sources = {"doc": ["doc"], "pair": ["pair"],
                   "full": ["full", "gaussian", "shuffle", "maxsum"]}
        if split != "target":
            sources.update(plain=["overlap", "bm25"], graph=GRAPH, tilt=["tilt", "cold"])
            for arm in ("edge", "cover", "linear", "rule"):
                sources[arm] = [arm]
        if split == "test":
            sources["neural"] = ["mini", "mini2", "bge", "bge2"]
            if (ROOT / "test-cpu.csv").exists():
                sources["cpu"] = [x+"_cpu" for x in sources["neural"]]
        for src, arms in sources.items():
            table = keyed(pre + src, "policy", "i")
            assert len(table) == self.n * len(arms), (pre, src)
            for arm in arms:
                data = [table[arm, str(i)] for i in range(self.n)]
                uv, ns, tok = (np.array([[int(r[f]) for f in fields] for r in data])
                               for fields in (("u", "v"), ("ns",), ("tokens",)))
                self.pred[arm], self.clock[arm], self.tok[arm] = uv, ns.ravel(), tok.ravel()
                assert (ns > 0).all() and ((tok > 0) if src in ("neural", "cpu") else (tok == 0)).all()
                self.hits[arm] = (self.G * membership(uv)).sum(axis=1)
        if split != "dev":
            hits = archive(pre + "expert")["hits"]
            assert hits.shape == (self.n,) and np.isin(hits, [0, 1, 2]).all()
            self.hits[BEAM] = hits.astype(int)
            self.clock[BEAM] = self.tok[BEAM] = np.full(self.n, np.nan)
        self.ok = {arm: h == 2 for arm, h in self.hits.items()}
        for arm in BASE[:3] if split == "target" else BASE:
            z = archive(pre + arm)["z"]
            assert z.shape == (self.n, 10 if arm == "doc" else 45)
            self.register(arm, z)
        equal(self.pred["full"], self.pred["maxsum"], (split, "max-sum"))
        self.projections()
        if split != "target":
            self.graph()
        if split == "test":
            self.encoder("")
            if "cpu" in sources:
                self.encoder("_cpu")

    def register(self, arm, z):
        self.scores[arm] = z
        uv, self.m[arm] = decisions(z)
        if arm in self.pred:
            equal(self.pred[arm], uv, (self.s, arm, "decision"))
        else:
            assert self.s == "target" and arm in ("tilt", "cold")
            self.pred[arm] = uv
            self.ok[arm] = np.all(uv == self.gold, axis=1)

    def projections(self):
        z = self.scores["full"]
        saved = meta(self.s + "-projection") if self.s != "target" else {}
        for arm, temp in (("gaussian", 0.), ("tilt", 1.), ("cold", .1)):
            w = z if not temp else np.exp((z - z.max(axis=1)[:, None]) / temp)
            # Preserve endpoint summation order for strict decisions near ties.
            sides = np.zeros((2, self.n, 10))
            for j, (a, b) in enumerate(PAIRS):
                sides[0, :, a] += w[:, j]
                sides[1, :, b] += w[:, j]
            y = sides.sum(axis=0)
            self.register(arm, y)
            x, _, rank, _ = np.linalg.lstsq(A, w.T, rcond=None)
            assert rank == 10
            residual = w - x.T @ A.T
            np.testing.assert_allclose(residual @ A, 0, atol=1e-10)
            np.testing.assert_allclose(y, x.T @ (A.T @ A), atol=1e-10, rtol=0)
            same = (self.pred["full"] == self.pred[arm]).all(axis=1)
            details = {}
            if temp:
                cert = self.m["full"] > temp * math.log(8)
                if self.s != "target":
                    assert (self.clock[arm] > self.clock["full"]).all()
            else:
                cert = self.m[arm] > 8 * np.ptp(residual, axis=1)
                idx = [INDEX[tuple(p)] for p in self.pred[arm]]
                regret = z.max(axis=1) - z[np.arange(self.n), idx]
                details.update(max_regret=regret.max(), positive_regret=(regret > 0).sum())
            assert not np.any(cert & ~same), (self.s, arm, "certificate")
            if saved:
                check(saved[arm if temp else "raw"], agreement=same.sum(), n=self.n,
                      certificate=cert.sum(), **details)

    def graph(self):
        packed = archive(self.s + "-graph-time")
        equal(packed["doc_ns"], self.clock["doc"], "document time")
        extra = packed["extra_ns"]
        assert extra.shape == (self.n, 5) and (extra > 0).all()
        equal(self.pred["bmfast"], self.pred["bm25"], "full text BM25")
        for j, arm in enumerate(GRAPH):
            base = self.clock["doc"] if j >= 2 else 0
            equal(self.clock[arm] - base, extra[:, j], (self.s, arm, "incremental time"))
        if self.s == "dev":
            conf = meta("graph-settings")
            digest = hashlib.sha256(self.scores["doc"].astype("<f8").tobytes()).hexdigest()
            check(conf, dev_n=self.n, dev_logits_sha256=digest)
            for key in GRAPH[2:]:
                grid, curve = conf["grid"][key], conf["dev_correct"][key]
                assert sorted(set(grid)) == grid and grid[0] == 0 and len(grid) == len(curve)
                assert self.ok["doc"].sum() == curve[0] and self.ok[key].sum() == max(curve)
                check(conf["selected"], **{key: grid[curve.index(max(curve))]})
        else:
            print(self.s, "graph extra ms", dict(zip(GRAPH, (extra.mean(axis=0)/1e6).round(5))))

    def encoder(self, suffix):
        for model in ("mini", "bge"):
            seen = []
            for j in range(32 if suffix else 1):
                b = archive(("cpu/" if suffix else "") + f"test-{model}-{j}")
                ids, length, add = b["i"], b["k"], b["extra"]
                seen.extend(ids.tolist())
                assert length.shape == (len(ids), 10) and ((length > 0) & (length <= 256)).all()
                assert ((add >= 9) & (add <= 2304) & (b["beam_ns"] > b["ns"])).all()
                uv, _ = decisions(b["x"])
                equal(b["pair"][:, 0], b["x"].argmax(axis=1), model)
                for tag, pred, duration, extra in [("", uv, b["ns"], 0),
                        ("2", np.sort(b["pair"], axis=1), b["beam_ns"], add)]:
                    key = model + tag + suffix
                    equal(self.pred[key][ids], pred, key)
                    equal(self.clock[key][ids], duration, key)
                    equal(self.tok[key][ids], length.sum(axis=1) + extra, key)
            equal(sorted(seen), np.arange(self.n), model)


def beam(p):
    obj = meta("paired-" + p.s)
    check(obj, policy=BEAM, split=p.s, mapped=p.n,
          revision="902980bfb5bd47a963569ab9c3621fd5ae81204a",
          blob="030c5f972311b2a1b78f756c877f633fcd6563e4",
          prediction_sha256="07e4d1c3bb75f9be87f26910d1cb4d350092e104e9ea085df6708176055d7e4c",
          validation_sha256="c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6")
    check(obj["full_development"], n=7405, exact=7204, em=7204/7405, f1=0.9854827819041189)
    assert obj["full_development"]["gold_counts"] == {"2": 7405}
    for key, mask in p.groups.items():
        h = p.hits[BEAM][mask]
        check(obj["panels"]["panel" if key == "all" else key], n=len(h),
              exact=(h == 2).sum(), em=(h == 2).mean(), recall=h.mean()/2)
    names = set(p.hits) - set(GRAPH) - {BEAM, "tilt", "cold"}
    assert set(obj["paired"]) == {x for x in names if not x.startswith(("mini", "bge"))}
    effects = {}
    for key, r in obj["paired"].items():
        delta = p.ok[key].astype(int) - p.ok[BEAM]
        check(r, n=p.n, exact=p.ok[key].sum(), wins=(delta > 0).sum(), losses=(delta < 0).sum())
        effects[key, "em"] = delta
        effects[key, "recall"] = (p.hits[key] - p.hits[BEAM]) / 2
    for (key, metric), (avg, lo, hi) in ci(92637, effects).items():
        check(obj["paired"][key][metric + "_minus_archive"], mean=avg, lo=lo, hi=hi)


def summaries(p):
    summary = keyed(p.s+"-summary", "policy", "panel")
    contrasts = keyed(p.s+"-contrasts", "right")
    factorial = keyed(p.s+"-factorial", "term")
    effects, values = {}, {}
    for arm, hit in p.hits.items():
        values[arm] = np.column_stack([p.ok[arm], hit / 2, p.clock[arm] / 1e6, p.tok[arm]])
        for key, use in p.groups.items():
            ok, rec, ms, tok = values[arm][use].T
            assert rec.mean() <= (1 + ok.mean())/2 + 1e-15
            check(summary.pop((arm, key)), split=p.s, n=len(ok), exact=int(ok.sum()),
                  em=ok.mean(), recall=rec.mean(), ms=ms.mean(),
                  p50=np.quantile(ms, .5), p95=np.quantile(ms, .95), tokens=tok.mean())
    assert not summary
    for arm in values.keys() - {"full"}:
        diff = values["full"] - values[arm]
        wins, losses = int((diff[:, 0] > 0).sum()), int((diff[:, 0] < 0).sum())
        count = wins + losses
        tail = sum(math.comb(count, j) for j in range(min(wins, losses)+1))
        prob = min(1., 2 * tail / 2**count)
        changed = "" if arm == BEAM else (p.pred[arm] != p.pred["full"]).any(axis=1).sum()
        check(contrasts[arm,], left="full", n=p.n, wins=wins, losses=losses, changed=changed, p=prob)
        for j, metric in enumerate(("em", "recall", "ms", "tokens")):
            effects[arm, metric] = diff[:, j]
    assert len(contrasts) == len(values)-1
    # Rows are pair, join, coverage, both, linear. Columns are signed contrasts.
    design = np.column_stack([p.ok[x] for x in ("pair", "edge", "cover", "full", "linear")])
    coeffs = {"join_on_cov": [0,0,-1,1,0], "coverage_on_join": [0,-1,0,1,0],
              "join_only": [-1,1,0,0,0], "cover_only": [-1,0,1,0,0],
              "interaction": [1,-1,-1,1,0], "linear_vs_full": [0,0,0,-1,1]}
    for name, weights in coeffs.items():
        effects[name, "factor"] = design @ weights
    for (key, field), (mu, lo, hi) in ci(57181, effects).items():
        if field == "factor":
            check(factorial.pop((key,)), split=p.s, mean=mu, lo=lo, hi=hi)
        else:
            check(contrasts[key,], **{field: mu, field+"_lo": lo, field+"_hi": hi})
    assert not factorial
    print(p.s, "exact / EM% / recall% / mean ms / tokens")
    for arm in sorted(values):
        em, rec, cost, tok = values[arm].mean(axis=0)
        print(f" {arm:14} {p.ok[arm].sum():4} {100*em:6.2f} {100*rec:6.2f} {cost:8.3f} {tok:8.2f}")


@lru_cache(None)
def tolerance(n, eps):
    """Count the error events with a common integer denominator."""
    p = Fraction(eps)
    good, bad = p.denominator - p.numerator, p.numerator
    total, tail = p.denominator**n, 0
    for k in range(n + 1):
        tail += math.comb(n, k) * bad**k * good**(n - k)
        if 20 * tail > total:
            return k
    raise ArithmeticError(eps)


def cutoff(margin, event, k):
    if k == 0:
        return math.inf
    items = sorted(margin[event], reverse=True)
    return items[k - 1] if len(items) >= k else -math.inf


def gates(dev, p):
    main = keyed(p.s+"-gates", "policy", "eps")
    logs = keyed(p.s+"-decisions", "policy", "eps", "i")
    effects = {}
    expert = p.ok[BEAM]
    for name in dev.m:
        cost = None
        for eps in ("0.005", "0.01", "0.02"):
            k = tolerance(dev.n, eps)
            t = cutoff(dev.m[name], ~dev.ok[name], k)
            train = dev.m[name] > t
            margin, correct = p.m[name], p.ok[name]
            local = margin > t
            hybrid = (local & correct) | (~local & expert)
            series = [logs.pop((name, eps, str(i))) for i in range(p.n)]
            for key, data in (("local", local), ("correct", correct), ("hybrid", hybrid)):
                equal([int(r[key]) for r in series], data.astype(int), (p.s, name, eps, key))
            actual = np.array([float(r["margin"]) for r in series])
            np.testing.assert_allclose(actual, margin, rtol=1e-13, atol=1e-14)
            equal(actual > float(main[name, eps]["t"]), local, "strict gate")
            times = np.array([int(r["local_ns"]) for r in series])
            if cost is not None:
                equal(cost, times, "cost across thresholds")
            cost = times
            assert (cost > p.clock["full" if name == "gaussian" else name]).all()
            delta = hybrid.astype(int) - expert
            count = local.sum()
            miss = int((local & ~correct).sum())
            row = main[name, eps]
            check(row, split=p.s, k=k, t=t, dev_skips=train.sum(),
                  dev_errors=(train & ~dev.ok[name]).sum(), n=p.n, local=count,
                  calls=p.n-count, local_miss=miss, saved=(delta > 0).sum(), lost=(delta < 0).sum(),
                  em=hybrid.mean(), beam=expert.mean(), cpu_ms=cost.sum()/(p.n*1e6),
                  random_em=expert.mean() + local.mean()*(correct.mean() - expert.mean()),
                  break_ms=cost.sum()/(count*1e6) if count else np.inf)
            q = float(row["upper"])
            assert 0 <= q <= 1 and math.isclose(bdtr(miss, p.n, q), .05, abs_tol=1e-10)
            effects[name, eps] = delta
            if eps == "0.005":
                print(p.s, name, "k / threshold / skips / local misses / hybrid / break ms",
                      k, t, count, miss, hybrid.sum(), row["break_ms"])
    assert not logs
    for index, (mu, lo, hi) in ci(23672, effects).items():
        check(main.pop(index), delta=mu, lo=lo, hi=hi)
    assert not main


@lru_cache(None)
def C(n, k):
    if k < 0 or k > n:
        return 0
    return math.comb(n, k)


def bound(n, a, b, k):
    prefix = b + k
    ways = sum(C(prefix, j)*C(n-prefix, a-j) for j in range(k))
    return Fraction(ways, C(n, a))


def exact_law(m, disagree, a, b, k):
    """Count masks by the first score tier containing the kth audited disagreement."""
    n, total = len(m), C(len(m), a)
    groups = Counter(m[disagree])
    start = overflow = 0
    chance = {}
    for score in sorted(set(m), reverse=True):
        width = groups[score]
        if width:
            for before in range(k):
                if start - before <= b:
                    continue
                # At least k-before from this tier. Count the excluded small
                # numbers of draws exactly, including partially audited ties.
                remaining = C(n-start, a-before)
                excluded = sum(C(width, j)*C(n-start-width, a-before-j)
                               for j in range(k-before))
                overflow += C(start, before)*(remaining-excluded)
            start += width
        # A fixed item is skipped iff it is outside the audit and fewer
        # than k other disagreements with at least its score were audited.
        for flag in (False, True):
            r = start - int(flag)
            if r >= 0:
                count = sum(C(r, j)*C(n-r-1, a-j) for j in range(k))
                chance[score, flag] = count / total
    # Remaining masks have fewer than k disagreements in the entire audit.
    for before in range(k):
        if start - before > b:
            overflow += C(start, before)*C(n-start, a-before)
    probs = np.array([chance[v, d] for v, d in zip(m, disagree)])
    assert 0 <= overflow <= total and ((0 <= probs) & (probs <= 1)).all()
    return probs, Fraction(overflow, total)


def target(p):
    n, a, budget = p.n, 910, 13
    alpha = Fraction(1, 20)
    # Adding one element to a fixed prefix can add at most one audited
    # element, so the events defining successive bounds are nested.
    k = 1
    while bound(n, a, budget, k+1) <= alpha:
        k += 1
    limit, nxt = bound(n, a, budget, k), bound(n, a, budget, k+1)
    assert k == 3 and limit <= alpha < nxt
    print("target k / upper / next", k, float(limit), float(nxt))
    audit = np.zeros(n, bool)
    rng = np.random.Generator(np.random.PCG64(576003))
    audit[rng.choice(n, a, replace=False)] = True
    masks = keyed("target-mask", "policy", "i")
    main, exact = keyed("target-routing", "policy"), keyed("target-exact", "policy")
    signals = archive("target-audit")
    possible = (p.G @ A.T) == p.hits[BEAM][:, None]
    for name, m in p.m.items():
        d, ok = signals[name+"_dis"], p.ok[name]
        assert d.dtype == bool and d.shape == (n,)
        equal(signals[name+"_ok"], ok, name)
        np.testing.assert_allclose(signals[name+"_m"], m, atol=1e-14, rtol=1e-13)
        # Require one common hidden Beam pair consistent with every local
        # comparator and the released overlap. A witness need not be unique.
        idx = np.array([INDEX[tuple(uv)] for uv in p.pred[name]])
        possible &= (idx[:, None] != np.arange(45)) == d[:, None]
        t = cutoff(m, audit & d, k)
        skip = (m > t) & ~audit
        changed = skip & d
        use = [masks.pop((name, str(i))) for i in range(n)]
        for col, values in (("audited", audit), ("skip", skip), ("changed", changed)):
            equal([int(row[col]) for row in use], values.astype(int), (name, col))
        expert = p.ok[BEAM]
        delta = ok.astype(int) - expert
        net = delta * skip
        r = main.pop((name,))
        check(r, N=n, a=a, B=budget, k=k, bound=float(limit), next_bound=float(nxt),
              threshold=t, skipped=skip.sum(), calls=(~skip).sum(), changed=changed.sum(),
              saved=(net > 0).sum(), lost=(net < 0).sum(), correct=expert.sum()+net.sum(),
              local=ok.sum(), expert=expert.sum(), disagreements=d.sum(),
              random_changed=skip.mean()*d.sum(), random_correct=expert.sum()+skip.mean()*delta.sum(),
              draws=5000)
        equal((signals[name+"_m"] > float(r["threshold"])) & ~audit, skip, "strict target")
        prob, over = exact_law(m, d, a, budget, k)
        assert over <= limit, name
        check(exact.pop((name,)), exact_skips=prob.sum(), expected_changes=prob[d].sum(),
              expected_net=prob @ delta, prob_over=float(over), draws=5000,
              observed_over=int(r["over_budget"])/5000)
        print("target", name, "skips / changes / hybrid / E[skips] / P(>B)",
              skip.sum(), changed.sum(), expert.sum()+net.sum(), prob.sum(), float(over))
    assert not main and not exact and not masks and possible.any(axis=1).all()
    print("target common Beam witnesses, unique", (possible.sum(axis=1) == 1).sum(), "/", n)


def strata(panels):
    data = keyed("strata", "split", "stratum")
    for p in panels:
        d = archive(p.s+"-strata")
        hit, seen, edges = d["hit"], d["seen"], d["edges"]
        assert hit.dtype == bool and np.isin(seen, [0,1,2]).all()
        assert ((edges >= hit.astype(int)) & (edges <= 44 + hit.astype(int))).all()
        rank = [sorted(range(10), key=v.__getitem__, reverse=True) for v in p.scores["doc"]]
        depth = np.array([max(order.index(u), order.index(v))+1
                          for order, (u, v) in zip(rank, p.gold)])
        equal(depth, d["depth"], p.s)
        equal(depth == 2, p.ok["doc"], p.s)
        masks = {"new": seen == 0, "one": seen == 1, "both": seen == 2, "match": hit,
                 "absent": ~hit, "depth2": depth == 2, "depth3": depth == 3,
                 "depth45": np.isin(depth, [4, 5]), "depth6+": depth >= 6}
        for tag, use in masks.items():
            counts = {name: p.ok[name][use].sum() for name in BASE}
            check(data.pop((p.s, tag)), n=use.sum(), edges=edges[use].mean(), **counts)
            print(p.s, tag, "n / doc / full", use.sum(), counts["doc"], counts["full"])
    assert not data


def repeats(dev, panels):
    data = keyed("replicates", "seed", "split")
    for seed in range(142, 147):
        scores = archive("seed-" + str(seed))
        for p in [dev] + panels:
            z = scores[p.s]
            if seed == 142:
                np.testing.assert_allclose(z, p.scores["full"], atol=1e-12, rtol=0)
            pred, margin = decisions(z)
            correct = (pred == p.gold).all(axis=1)
            if p is dev:
                t = cutoff(margin, ~correct, tolerance(p.n, "0.005"))
                continue
            skip = margin > t
            check(data.pop((str(seed), p.s)), n=p.n, exact=correct.sum(), threshold=t,
                  skips=skip.sum(), missed=(skip & ~correct).sum(),
                  hybrid=correct[skip].sum()+p.ok[BEAM][~skip].sum())
    assert not data


def gaussian_iteration(panels):
    """Symmetry reduction. Message i->j is a*y_i+b*y_j+c*sum(y)."""
    data = keyed("gbp-iteration", "split", "T", "steps")
    for p in panels:
        for arm, t in (("gaussian","0.0"), ("tilt","1.0"), ("cold","0.1")):
            y = p.scores[arm]
            total = y.sum(axis=1, keepdims=True)
            solution = np.linalg.solve(A.T @ A, y.T).T
            J = a = b = c = 0.
            for step in range(1, 129):
                # Sum over the eight senders other than i,j, then damp 1/2.
                d = 9 + 8*J
                J, a, b, c = ((J - 1/d)/2, (a - (1-a+8*b)/d)/2,
                              (b + a/d)/2, (c - (a+8*c)/d)/2)
                if step not in (1, 4, 8, 16, 32, 64, 128):
                    continue
                # Positive coefficient gives exactly the same order on all
                # 10 nodes, hence no regret in real arithmetic.
                assert (1-a+9*b)/(9+9*J) > 0
                estimate = ((1-a+9*b)*y + (a+9*c)*total)/(9+9*J)
                check(data.pop((p.s, t, str(step))), directed_updates=90*step,
                      max_abs=np.max(np.abs(estimate-solution)), nonopt=0, max_regret=0.)
    assert not data


def main():
    for arm, dim in zip(BASE, (40, 80, 132, 112, 100, 132)):
        d = meta(arm)
        check(d, train_rows=20000 * (10 if arm == "doc" else 9), features=dim)
        assert min(d[k] for k in ("assembly_ns", "fit_ns", "model_bytes")) > 0
    dev = Panel("dev")
    panels = [Panel(name) for name in ("test", "confirm")]
    for p in panels:
        beam(p)
        summaries(p)
        gates(dev, p)
    batch = Panel("target")
    beam(batch)
    target(batch)
    optional = {"strata": (strata, (panels,)), "replicates": (repeats, (dev, panels)),
                "gbp-iteration": (gaussian_iteration, (panels,))}
    for name, (fn, args) in optional.items():
        if (ROOT / (name+".csv")).exists():
            fn(*args)
            print("checked", name)
        else:
            print("ABSENT", name)
    print("PASS released rank replay, conditional on per-query measurements, Beam hits,"
          " disagreement bits and annotations. No private ID alignment or 5,000-mask rerun.")


if __name__ == "__main__":
    main()
