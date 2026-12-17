"""Listwise HotpotQA replication on the first 384 fresh test questions.

From the experiment root, run one worker per k=0,...,31:
  RELAY_Q05=private/Q05 python3 -Bu code/listwise.py infer k 32
  python3 -Bu code/listwise.py merge 32
  python3 -Bu code/listwise.py check 32

Only 'infer' opens questions and the local checkpoint. Only 'merge' opens
the key file, after all decisions are frozen. 'check' needs only NumPy,
the de-identified numerical shards and the published decision table.
Optional --all-orders on every infer worker adds the other eight rotations.
Never stage private/ for public release.
"""
import argparse
import csv
import hashlib
import itertools as it
import json
import os
from pathlib import Path
import time

import numpy as np

N = 384
FULL = list(range(10))
EDGES = list(it.combinations(range(5), 2))
STARS = [[u for u, edge in enumerate(EDGES) if a in edge] for a in range(5)]
SWAP = [s[2:]+s[:2] for s in STARS]
LETTERS = "ABCDEFGHIJ"
OUT = Path("results")
RUNS = OUT / "listwise"
ENC = 128

if not __debug__:
    raise RuntimeError("Keep assertions enabled")


def rotation(j):
    return FULL[j:] + FULL[:j]


def text(row, ids):
    lines = []
    for letter, j in zip(LETTERS, ids):
        title, body = row['docs'][j]
        lines.append(letter+". "+" ".join(title.split())+" | "+" ".join(body.split()[:12]))
    return [dict(role="system", content="You are a helpful assistant."),
            dict(role="user", content=("Which article provides the best evidence for answering the question? "
                                       "Reply with its letter only.\nQuestion: "+row['q']+
                                       "\n"+"\n".join(lines)+"\nLetter:"))]


def rank(ids, scores):
    return [j for _, j in sorted(zip((-v for v in scores), ids))]


def top(z):
    return tuple(sorted(rank(FULL, np.round(z, 10))[:2]))


def menu_order(i):
    names = ["direct", "half", "initial", "shift", "window"]
    j = i % len(names)
    return names[j:]+names[:j]


def ordered_calls(i, ask, all_orders=False):
    """Identical item-dependent interleaving to the earlier two-order test."""
    groups = dict(initial=STARS, shift=SWAP, direct=[FULL], half=[rotation(5)])
    calls = {}
    for key in menu_order(i):
        if key == "window":
            line, history = FULL.copy(), []
            for lo in (6, 4, 2, 0):
                ids = line[lo:lo+4]
                p = ask(ids)
                history.append(p)
                line[lo:lo+4] = rank(ids, p["scores"])
            calls[key] = history
        else:
            calls[key] = [ask(ids) for ids in groups[key]]
    # The optional pair is selected using initial star packets alone.
    _, pair = candidates(calls["initial"])
    calls["pair"] = [] if pair is None else [ask(pair)]
    if all_orders:
        calls["extra"] = [ask(rotation(j)) for j in range(1,10) if j != 5]
    return calls


def observations(calls):
    return np.asarray([p['scores'] for p in calls], dtype=np.float64)


def integrate(data, omitted):
    """Solve exact integer differences on four retained stars, x[0]=0."""
    graph = [[] for _ in FULL]
    for j, (ids, vec) in enumerate(zip(STARS, data)):
        if j == omitted:
            continue
        for u, s in zip(ids[1:], vec[1:]):
            delta = int(s-vec[0])
            graph[ids[0]].append((u, delta))
            graph[u].append((ids[0], -delta))
    z = [None]*10
    z[0] = 0
    pending = [0]
    while pending:
        a = pending.pop()
        for b, delta in graph[a]:
            val = z[a]+delta
            if z[b] is None:
                z[b] = val
                pending.append(b)
            elif z[b] != val:
                return None
    assert None not in z
    return tuple(z)


def candidates(initial):
    data = np.rint(ENC*observations(initial)).astype(np.int64)
    options = {integrate(data, j) for j in range(5)} - {None}
    assert len(options) <= 2
    if len(options) < 2:
        return sorted(options), None
    first, second = sorted(options)
    d = np.subtract(first, second)
    u, = np.flatnonzero(d != np.median(d))
    return sorted(options), [int(u), int(u == 0)]


def audit(calls):
    options, pair = candidates(calls["initial"])
    if pair is not None:
        p, = calls["pair"]
        assert p["ids"] == pair
        a,b = pair
        y = np.rint(ENC*np.array(p["scores"])).astype(np.int64)
        # Each of the two feasible explanations has already spent its
        # single bad-packet allowance, so the new pair must agree exactly.
        options = [z for z in options if z[b]-z[a] == y[1]-y[0]]
    return top(options[0]) if len(options) == 1 else None


def load_model():
    import torch
    import transformers
    from transformers import AutoTokenizer, AutoModelForCausalLM
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.set_grad_enabled(False)
    torch.manual_seed(46285)
    loc = Path(os.environ.get("RELAY_Q05", os.environ.get("DISTRICT_Q05", "private/Q05")))
    tok = AutoTokenizer.from_pretrained(loc, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(loc, torch_dtype=torch.float32,
                attn_implementation="sdpa", local_files_only=True).eval()
    ids = [tok.encode(c, add_special_tokens=False) for c in LETTERS]
    assert all(len(t) == 1 for t in ids) and model.lm_head.bias is None
    weights = model.lm_head.weight.detach()[[z[0] for z in ids]].float()

    def ask(row, group):
        start = time.perf_counter_ns()
        seq = tok.apply_chat_template(text(row, group), tokenize=True, add_generation_prompt=True)
        assert 0 < len(seq) < 8192
        h = model.model(torch.tensor([seq]), use_cache=False).last_hidden_state[0,-1]
        logits = (weights[:len(group)] @ h.float()).tolist()
        ns = time.perf_counter_ns()-start
        assert np.isfinite(logits).all()
        return dict(ids=group, scores=logits, nt=len(seq), ns=ns)

    meta = dict(model="Qwen2.5-0.5B-Instruct", threads=torch.get_num_threads(),
                torch=str(torch.__version__), transformers=str(transformers.__version__),
                dtype="fp32", batch=1, attention="sdpa",
                config=hashlib.sha256((loc/"config.json").read_bytes()).hexdigest())
    dummy = dict(q="Which article discusses music?",
                 docs=[["Title %d" % i, "An example of a short sentence about an article on music."]
                       for i in FULL])
    for ids in (FULL, STARS[0]):
        ask(dummy, ids)
    return ask, meta


def save_json(dest, obj):
    tmp = dest.with_suffix(".partial")
    tmp.write_text(json.dumps(obj, separators=(",",":"), allow_nan=False)+"\n")
    tmp.replace(dest)


def infer(k, parts, all_orders):
    assert 0 <= k < parts <= N
    RUNS.mkdir(parents=True, exist_ok=True)
    with Path("private/test.jsonl").open("rb") as h:
        raw = list(it.islice(h, N))
    assert len(raw) == N
    ask, meta = load_model()
    block = dict(k=k, parts=parts, n=N, meta=meta, all_orders=all_orders,
                 data=hashlib.sha256(b"".join(raw)).hexdigest(), version=1, items={})
    dest = RUNS / f"{k:03d}.json"
    if dest.exists():
        old = json.loads(dest.read_text())
        assert all(block[key] == old[key] for key in block if key != "items")
        block = old
    print("worker", k, "parts", parts, "all_orders", all_orders, meta, flush=True)
    for i in range(k, N, parts):
        if str(i) in block["items"]:
            continue
        row = json.loads(raw[i])
        assert set(row) == {"q","docs"} and len(row["docs"]) == 10
        start = time.monotonic()
        block["items"][str(i)] = ordered_calls(i, lambda ids: ask(row, ids), all_orders)
        save_json(dest, block)
        print("item", i, "seconds", round(time.monotonic()-start, 3), flush=True)
    print("PASS worker", k, len(block["items"]), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest="op", required=True)
    p = cmd.add_parser("infer")
    p.add_argument("k", type=int)
    p.add_argument("parts", type=int)
    p.add_argument("--all-orders", action="store_true")
    for mode in ("merge", "check"):
        cmd.add_parser(mode).add_argument("parts", type=int)
    args = parser.parse_args()
    if args.op == "infer":
        infer(args.k, args.parts, args.all_orders)
    else:
        replay(args.parts, args.op == "merge")


def read_runs(parts):
    """Require a complete, consistently staged run and replay every menu."""
    files = sorted(RUNS.glob("???.json"))
    assert 1 <= parts <= N and len(files) == parts
    records = {}
    signature = None
    for k, path in enumerate(files):
        run = json.loads(path.read_text())
        assert run["k"] == k == int(path.stem) and run["parts"] == parts
        assert run["n"] == N and run["version"] == 1
        desc = {key: run[key] for key in ("n","parts","meta","data","all_orders","version")}
        if signature is None:
            signature = desc
        assert desc == signature
        assert set(run["items"]) == {str(i) for i in range(k, N, parts)}
        for key, calls in run["items"].items():
            i = int(key)
            sequence = menu_order(i)+["pair"]+(["extra"] if run["all_orders"] else [])
            stream = iter(p for name in sequence for p in calls[name])

            def replay_ask(ids):
                p = next(stream)
                assert p["ids"] == ids and len(p["scores"]) == len(ids)
                assert np.isfinite(p["scores"]).all() and p["ns"] > 0 and p["nt"] > 0
                assert set(p) == {"ids","scores","ns","nt"}
                return p

            assert ordered_calls(i, replay_ask, run["all_orders"]) == calls
            assert next(stream, None) is None and i not in records
            records[i] = calls
    assert set(records) == set(range(N))
    return [records[i] for i in range(N)], signature


def gaussian(y, omitted=-1, slot=False):
    """Centered Gaussian least squares with one nuisance origin per chart.

    Optional slot coefficients use the same four effects across all stars
    in this single query. Fix x[0] and the first slot effect to zero.
    """
    keep = np.arange(5) != omitted
    select = np.eye(10)[np.asarray(STARS)[keep]].reshape(-1,10)[:,1:]
    offsets = np.repeat(np.eye(int(keep.sum())), 4, axis=0)
    A = np.column_stack([select, offsets])
    if slot:
        A = np.column_stack([A, np.tile(np.eye(4)[:,1:], (5,1))])
    b = y[keep].ravel()
    theta, _, rank_A, _ = np.linalg.lstsq(A, b, rcond=None)
    assert rank_A == A.shape[1]
    return float(np.sum((A@theta-b)**2)), np.r_[0., theta[:9]]


def aggregate(packets, rule):
    total = np.zeros(10)
    for p in packets:
        ids, y = p["ids"], p["scores"]
        ordered = rank(ids, y)
        if rule == "plurality":
            total[ordered[0]] += 1
        elif rule == "borda":
            total[ordered] += np.arange(len(ids)-1,-1,-1)
        elif rule == "rrf":
            total[ordered] += 1./(60+np.arange(1,len(ids)+1))
        elif rule == "mean":
            total[ids] += y
        else:
            raise ValueError(rule)
    return top(total/len(packets))


def policies(calls):
    y = observations(calls["initial"])
    shifted = np.roll(observations(calls["shift"]), 2, axis=1)
    gbp = top(gaussian(y)[1])
    fits = [gaussian(y, j) for j in range(5)]
    trim = top(min(fits, key=lambda f: f[0])[1])
    exact = audit(calls)
    line = FULL.copy()
    for lo, p in zip((6,4,2,0), calls["window"]):
        assert p["ids"] == line[lo:lo+4]
        line[lo:lo+4] = rank(p["ids"], p["scores"])
    initial = calls["initial"]
    original = calls["direct"]
    half = calls["half"]
    two = original+half
    # Each tuple contains the predicted pair, charged packets, and waves.
    arms = {
        "gbp": (gbp, initial, 1),
        "trim": (trim, initial, 1),
        "plurality": (aggregate(initial, "plurality"), initial, 1),
        "borda": (aggregate(initial, "borda"), initial, 1),
        "rrf": (aggregate(initial, "rrf"), initial, 1),
        "slot": (top(gaussian(y, slot=True)[1]), initial, 1),
        "swap": (top(gaussian(shifted)[1]), calls["shift"], 1),
        "both": (top(gaussian((y+shifted)/2)[1]), initial+calls["shift"], 1),
        "window": (tuple(sorted(line[:2])), calls["window"], 4),
        "direct": (aggregate(original, "mean"), original, 1),
        "half": (aggregate(half, "mean"), half, 1),
        "rot": (aggregate(two, "mean"), two, 1),
        "rot_rrf": (aggregate(two, "rrf"), two, 1),
        # The pair fields always contain integer IDs. On strict refusal they
        # are the forced GBP fallback, never counted as certified answers.
        "audit_gbp": (gbp if exact is None else exact, initial+calls["pair"],
                      1+int(bool(calls["pair"]))),
    }
    if "extra" in calls:
        all_rotations = two+calls["extra"]
        assert len({tuple(p["ids"]) for p in all_rotations}) == 10
        for name, method in (("rot10","mean"), ("rrf10","rrf"), ("borda10","borda")):
            arms[name] = (aggregate(all_rotations,method), all_rotations, 1)
    return arms, exact is None


# Every simple cycle of the five packet vertices, up to reversal and origin.
CYCLES = [s for length in (3,4,5) for s in it.permutations(range(5), length)
          if s[0] == min(s) and s[1] < s[-1]]
assert len(CYCLES) == 37


def tolerances(y):
    """Minimum allowable error on within-packet differences, in logit units."""
    d = np.zeros((5,5))
    for item, (a,b) in enumerate(EDGES):
        d[a,b] = y[a,STARS[a].index(item)] - y[b,STARS[b].index(item)]
        d[b,a] = -d[a,b]
    vals = [(s, abs(sum(d[a,b] for a,b in zip(s,s[1:]+s[:1])))/len(s))
            for s in CYCLES]
    return (max(v for s,v in vals),
            min(max(v for s,v in vals if omit not in s) for omit in range(5)))


def evaluate_one(i, calls):
    arms, refusal = policies(calls)
    out = []
    for name, ((u,v), packets, waves) in arms.items():
        assert 0 <= u < v <= 9
        nt = sum(p["nt"] for p in packets)
        out.append(dict(i=i,policy=name,u=u,v=v,ns=sum(p["ns"] for p in packets),
                        tokens=nt+len(packets),calls=len(packets),
                        items=sum(len(p["ids"]) for p in packets),
                        input=nt,output=len(packets),waves=waves,
                        abstain=int(name == "audit_gbp" and refusal)))
    y = observations(calls["initial"])
    shifted = np.roll(observations(calls["shift"]), 2, axis=1)
    eps0, eps1 = tolerances(y)
    coded = tolerances(np.rint(ENC*y)/ENC)[1]
    choices, pair = candidates(calls["initial"])
    assert (coded == 0) == bool(choices)
    all_full = calls["direct"]+calls["half"]+calls.get("extra", [])
    full_pairs = [aggregate([p],"mean") for p in all_full]
    diag = dict(i=i,eps0=eps0,eps1=eps1,eps1code=coded,
                eps1shift=tolerances(shifted)[1],list_size=len(choices),
                probe=int(pair is not None),abstain=int(refusal),
                local_flips=int(np.sum(y.argmax(1) != shifted.argmax(1))),
                packet_drift=float(np.median(np.ptp(y-shifted,axis=1))),
                gbp_flip=int(arms["gbp"][0] != arms["swap"][0]),
                ten_flip=int(arms["direct"][0] != arms["half"][0]),
                unique_full_pairs=len(set(full_pairs)))
    return out, diag


def table(path, rows, save):
    if save:
        with path.open("w",newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    else:
        with path.open(newline="") as f:
            saved = list(csv.DictReader(f))
        assert len(saved) == len(rows)
        for old,row in zip(saved,rows):
            assert old.keys() == row.keys()
            for key, val in row.items():
                if str(val) != old[key]:
                    assert isinstance(val, (float,np.floating)) and abs(float(old[key])-val) < 1e-10


def summary(decisions, diagnostics, signature):
    # Do not open any keys until predictions are frozen and saved.
    with Path("private/testkey.jsonl").open() as f:
        keys = [json.loads(line) for line in it.islice(f,N)]
    assert len(keys) == N == len({k["uid"] for k in keys})
    target = [set(k["gold"]) for k in keys]
    assert all(len(v) == 2 and v <= set(FULL) for v in target)
    methods = list(dict.fromkeys(r['policy'] for r in decisions))
    boot = np.random.default_rng(584813).multinomial(N, np.full(N,1/N), size=5000)/N

    def stats(x):
        return [float(x.mean()), *np.percentile(boot@x,[2.5,97.5]).tolist()]

    rows = []
    for name in methods:
        cells = [r for r in decisions if r["policy"] == name]
        assert [r["i"] for r in cells] == list(range(N))
        hits = np.array([len(target[i] & {r["u"],r["v"]}) for i,r in enumerate(cells)])
        both = (hits == 2).astype(float)
        if name == "gbp":
            reference = both
        correct, lo, hi = stats(both)
        delta, dlo, dhi = stats(both-reference)
        def arr(key):
            return np.array([r[key] for r in cells])
        answered = arr("abstain") == 0
        row = dict(policy=name,n=N,both=correct,lo=lo,hi=hi,recall=hits.mean()/2,
                   delta_gbp=delta,delta_lo=dlo,delta_hi=dhi,
                   wins=int(sum(both>reference)),losses=int(sum(both<reference)),
                   abstain=int((~answered).sum()),answered=int(answered.sum()),
                   conditional_both=float(both[answered].mean()) if answered.any() else "",
                   calls=arr("calls").mean(),items=arr("items").mean(),
                   tokens=arr("tokens").mean(),waves=arr("waves").mean(),
                   mean_s=arr("ns").mean()/1e9,median_s=np.median(arr("ns"))/1e9,
                   p95_s=np.percentile(arr("ns"),95)/1e9)
        rows.append(row)
        print(name, "pair fraction / recall / tokens / seconds / abstentions",
              *(round(row[k],5) for k in ("both","recall","tokens","mean_s","abstain")))
    table(OUT/"listwise_summary.csv", rows, True)
    def a(key):
        return np.array([r[key] for r in diagnostics])
    details = dict(n=N, all_orders=signature["all_orders"], meta=signature["meta"],
                   raw_ok=int(sum(a("eps1") < 1e-9)),grid_ok=int(sum(a("eps1code") == 0)),
                   within_grid=int(sum(a("eps1") <= 1/ENC+1e-9)),
                   median_eps0=float(np.median(a("eps0"))),median_eps1=float(np.median(a("eps1"))),
                   quartiles_eps1=np.percentile(a("eps1"),[25,75]).tolist(),
                   probes=int(sum(a("probe"))),refusals=int(sum(a("abstain"))),
                   local_flips=int(sum(a("local_flips"))),gbp_flips=int(sum(a("gbp_flip"))),
                   ten_flips=int(sum(a("ten_flip"))),
                   median_distinct_pairs=float(np.median(a("unique_full_pairs"))))
    save_json(OUT/"listwise_report.json",details)
    print(json.dumps(details))


def replay(parts, merge):
    records, signature = read_runs(parts)
    rows, diag = [], []
    for i, calls in enumerate(records):
        batch, info = evaluate_one(i,calls)
        rows.extend(batch)
        diag.append(info)
    table(OUT/"listwise.csv", rows, merge)
    table(OUT/"listwise_diagnostics.csv", diag, merge)
    if merge:
        summary(rows, diag, signature)
    print("PASS listwise", "merge" if merge else "check", N, len(rows))


if __name__ == "__main__":
    main()
