"""Lightweight lexical and graph baselines. Run from the experiment root.

  python3 -Bu code/graph.py dev test
  python3 -Bu code/graph.py confirm

Only the dev branch opens a key file. The two BM25 paths use no trained
scorer. The three graph policies charge the recorded document-scoring time
plus graph construction, propagation and selection on each question.
"""
import os
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"

from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
from features import STOP, get, key, prepare, strip, words

RESULTS = Path("results")
SETTINGS = RESULTS / "graph-settings.json"
POLICIES = ("bmfast", "title", "expand", "ppr", "laplace")
GRID = {
    "expand": [0., .25, .5, 1., 2., 4., 8., 16.],
    "ppr": [0., .05, .1, .2, .35, .5, .65, .75, .85, .95],
    "laplace": [0., .03125, .0625, .125, .25, .5, 1., 2., 4., 8.],
}
CLOCK = time.perf_counter_ns
if not __debug__:
    raise RuntimeError("Keep assertions enabled")


def highest(scores):
    return tuple(sorted(map(int, np.argsort(-scores, kind="stable")[:2])))


def bm25(row, only_title):
    """Compute exactly the first point feature without all the other ones."""
    q = set(words(row["q"]))
    terms = []
    body_len = title_len = 0
    df = Counter()
    for title, body in row["docs"]:
        t = words(title)
        b = [] if only_title else words(body)
        title_len += len(t)
        body_len += len(b)
        # Counts outside q do not contribute to a single BM25 score.
        freq = Counter(w for w in t+b if w in q)
        df.update(freq.keys())
        terms.append((freq, len(t)+len(b)))
    avg = body_len/10 + title_len/10
    if not avg:
        return np.zeros(10, dtype=np.float32)
    idf = {w: math.log(11/(n+.5)) for w,n in df.items()}
    vec = [sum(idf[w]*(counts[w]*2.2) /
               (counts[w]+1.2*(.25+.75*length/avg)) for w in sorted(counts))
           for counts,length in terms]
    return np.asarray(vec, dtype=np.float32)


def edges(row):
    """A[i,j] indicates an unambiguous title j mentioned in body i."""
    titles = [words(strip(name)) for name,_ in row["docs"]]
    names = list(map(key, titles))
    count = Counter(names)
    targets = [(j,s) for j,s in enumerate(names) if count[s] == 1 and set(titles[j])-STOP]
    A = np.zeros((10,10))
    for i,(_, body) in enumerate(row["docs"]):
        passage = key(words(body))
        for j,s in targets:
            if j != i and s in passage:
                A[i,j] = 1.
    return A


def personalized(A, z):
    w = np.exp(z-z.max())
    prior = w/w.sum()
    degree = A.sum(axis=1)
    P = A/np.maximum(degree[:,None], 1)
    P[degree == 0] = prior
    return P, prior


def laplacian(A):
    W = np.maximum(A, A.T)
    return np.diag(W.sum(axis=1))-W


def propagate(name, z, A, param):
    if param == 0.:
        return highest(z)
    if name == "expand":
        seed = int(z.argmax())
        adjusted = z + param*A[seed]
        adjusted[seed] = -np.inf
        return tuple(sorted((seed, int(adjusted.argmax()))))
    if name == "ppr":
        P, b = personalized(A,z)
        p = np.linalg.solve(np.eye(10)-param*P.T, (1-param)*b)
        # Deterministic index tie break for equal masses up to roundoff.
        return highest(np.round(p, 14))
    assert name == "laplace"
    x = np.linalg.solve(np.eye(10)+param*laplacian(A), z)
    return highest(np.round(x, 12))


def read_base(split, n):
    path = RESULTS / (split+"-doc.npz")
    with np.load(path, allow_pickle=False) as f:
        logits = f["z"].astype(np.float64)
    assert logits.shape == (n,10) and np.isfinite(logits).all()
    with path.with_suffix(".csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == n
    for i,r in enumerate(rows):
        assert int(r["i"]) == i and r["policy"] == "doc"
        assert highest(logits[i]) == (int(r["u"]),int(r["v"]))
        assert int(r["tokens"]) == 0 and int(r["ns"]) > 0
    return logits, np.asarray([int(r["ns"]) for r in rows], dtype=np.int64)


def tune(rows, logits):
    assert len(rows) == len(logits) == 1500
    with Path("private/devkey.jsonl").open() as f:
        keys = [json.loads(line) for line in f]
    assert len(keys) == len(rows) == len({k["uid"] for k in keys})
    target = [tuple(sorted(k["gold"])) for k in keys]
    for row, info in zip(rows, keys):
        identity = hashlib.sha256(" ".join(words(row["q"])).encode()).hexdigest()
        assert identity == info["uid"]
    graph = [edges(row) for row in rows]
    table, selected = {}, {}
    for name, grid in GRID.items():
        curve = []
        for par in grid:
            decisions = [propagate(name,z,A,par) for z,A in zip(logits,graph)]
            if par == 0.:
                assert decisions == [highest(z) for z in logits]
            curve.append(sum(x == y for x,y in zip(decisions,target)))
        table[name] = curve
        selected[name] = grid[curve.index(max(curve))]
        print("dev", name, grid, curve, "selected", selected[name], flush=True)
    # Freeze the dev result. Test and confirm never choose parameters.
    info = dict(grid=GRID, dev_n=len(rows), dev_correct=table, selected=selected,
                dev_logits_sha256=hashlib.sha256(logits.astype("<f8").tobytes()).hexdigest())
    if SETTINGS.exists():
        assert json.loads(SETTINGS.read_text()) == info, "Changed development run"
    else:
        SETTINGS.write_text(json.dumps(info,indent=2)+"\n")
    return selected


def frozen():
    info = json.loads(SETTINGS.read_text())
    assert info["grid"] == GRID and info["dev_n"] == 1500
    for name, grid in GRID.items():
        hits = info["dev_correct"][name]
        assert len(hits) == len(grid) and all(0 <= x <= 1500 for x in hits)
        assert info["selected"][name] == grid[hits.index(max(hits))]
    return info["selected"]


def verify(split, rows, Z, choices, observed, scores):
    """Run the slower reference and fixed point checks outside the timer."""
    original = RESULTS / (split+"-plain.csv")
    if original.exists():
        with original.open(newline="") as f:
            baseline = [d for d in csv.DictReader(f) if d["policy"] == "bm25"]
        assert len(baseline) == len(rows)
    counts = []
    for i,(row,z) in enumerate(zip(rows,Z)):
        for name in POLICIES[:2]:
            source = row if name == "bmfast" else dict(q=row["q"],
                           docs=[[t,""] for t,_ in row["docs"]])
            if name == "title" and not any(words(t) for t,_ in row["docs"]):
                ref = np.zeros(10,dtype=np.float32)
            else:
                ref = np.asarray(prepare(source)[-2],np.float32)[:,0]
            assert np.array_equal(ref,scores[name][i]) and highest(ref) == observed[name][i]
        if original.exists():
            d = baseline[i]
            assert int(d["i"]) == i and observed["bmfast"][i] == (int(d["u"]),int(d["v"]))
        A = edges(row)
        counts.append(int(A.sum()))
        # Independent order of updates for the two linear systems.
        P, b = personalized(A,z)
        a = choices["ppr"]
        assert np.allclose(P.sum(1),1.)
        p = np.linalg.solve(np.eye(10)-a*P.T, (1-a)*b)
        assert p.min() >= -1e-12 and abs(p.sum()-1.) < 1e-10
        assert np.max(abs((1-a)*b+a*P.T@p-p)) < 1e-10
        L, lam = laplacian(A), choices["laplace"]
        x = np.linalg.solve(np.eye(10)+lam*L, z)
        assert abs(x.sum()-z.sum()) < 1e-9 and np.max(abs(x-z+lam*L@x)) < 1e-9
        if a > 0:
            assert observed["ppr"][i] == highest(np.round(p,14))
        if lam > 0:
            assert observed["laplace"][i] == highest(np.round(x,12))
        seed, other = map(int, np.argsort(-z,kind="stable")[:2])
        winner = max((j for j in range(10) if j != seed),
                     key=lambda j: z[j]+choices["expand"]*A[seed,j])
        assert observed["expand"][i] == tuple(sorted((seed,winner)))
    print("PASS",split,"BM25 and title scores",len(rows)*20,
          "saved bm25 checked",original.exists(),"arcs",sum(counts),
          "empty graphs",counts.count(0),flush=True)


def run(split):
    assert split in ("dev","test","confirm")
    rows = get(split)
    n = len(rows)
    assert n == (1500 if split == "dev" else 1536)
    z, base_ns = read_base(split,n)
    params = tune(rows,z) if split == "dev" else frozen()

    def timed(name,row,s):
        start = CLOCK()
        if name in ("bmfast","title"):
            values = bm25(row, name == "title")
            result = highest(values)
        else:
            # Do not reuse edges across policies. Even a zero selected
            # coefficient pays the graph-building cost in this benchmark.
            values = None
            result = propagate(name,s,edges(row),params[name])
        return result, CLOCK()-start, values

    for row,s in zip(rows[:4],z[:4]):
        for name in POLICIES:
            timed(name,row,s)
    extras = np.empty((n,5),dtype=np.int64)
    observed = {name:[] for name in POLICIES}
    scores = {"bmfast":[], "title":[]}
    records = []
    for i,(row,s) in enumerate(zip(rows,z)):
        # Rotate the execution order, preserve a fixed output column order.
        for step in range(5):
            j = (i+step)%5
            name = POLICIES[j]
            pair,elapsed,values = timed(name,row,s)
            observed[name].append(pair)
            if name in scores:
                scores[name].append(values)
            extras[i,j] = elapsed
        for j,name in enumerate(POLICIES):
            ns = int(extras[i,j])+(int(base_ns[i]) if name in GRID else 0)
            records.append((i,name,*observed[name][i],ns,0))
    assert np.all(extras>0)
    verify(split,rows,z,params,observed,scores)
    dest = RESULTS/(split+"-graph.csv")
    with dest.open("w",newline="") as f:
        w = csv.writer(f,lineterminator="\n")
        w.writerow(["i","policy","u","v","ns","tokens"])
        w.writerows(records)
    # Column order in this small audit file matches POLICIES above.
    np.savez_compressed(RESULTS/(split+"-graph-time.npz"),
                        extra_ns=extras,doc_ns=base_ns)
    for j,name in enumerate(POLICIES):
        full = extras[:,j]+(base_ns if name in GRID else 0)
        print(split,name,"mean local ms",extras[:,j].mean()/1e6,
              "mean charged ms",full.mean()/1e6,
              "median charged ms",np.median(full)/1e6,flush=True)
    print("PASS graph",split,len(records),flush=True)


if __name__ == "__main__":
    for split in sys.argv[1:] or ["dev","test"]:
        run(split)
