"""Check and summarize anonymized numeric traces. No model, source data or answer key."""
import csv
import itertools
import json
import sys
from pathlib import Path

import numpy as np


def write_csv(path, rows):
    assert rows
    tmp = path.with_suffix(".partial")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def summarize(root):
    meta = json.loads((root / "meta.json").read_text())
    n = meta["n"]
    assert n == 384
    with (root / "rows.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    names = sorted({r["policy"] for r in rows})
    assert {"closed", "all10", "oracle"} <= set(names)
    index, calls = {}, {}
    for row in rows:
        i, p = int(row["i"]), row["policy"]
        assert 0 <= i < n and (i, p) not in index
        index[i,p] = row
        k = int(row["documents"])
        assert k == {"closed":0, "all10":10}.get(p, 2)
        assert 0 <= int(row["hits"]) <= min(2, k)
        if p in ("oracle", "all10"):
            assert int(row["hits"]) == 2
        assert 0 <= float(row["f1"]) <= 1 and int(row["em"]) in (0, 1)
        assert int(row["ns"]) > int(row["prep_ns"]) > 0
        assert int(row["input"]) > 0 and 0 < int(row["output"]) <= meta["reader"]["limit"]
        assert not int(row["capped"]) or int(row["output"]) == meta["reader"]["limit"]
        assert len(row["prompt"]) == 64
        key = (i, row["prompt"])
        measurement = {a:row[a] for a in ("em","f1","empty","input","output","capped","ns","prep_ns")}
        assert calls.setdefault(key, measurement) == measurement
    assert len(index) == n * len(names) == len(rows)
    for i in range(n):
        oracle = index[i,"oracle"]
        for p in names:
            row = index[i,p]
            if int(row["documents"]) == 2 and int(row["hits"]) == 2:
                assert row["prompt"] == oracle["prompt"]
    def totals(seq):
        return dict(calls=len(seq), input=sum(int(r["input"]) for r in seq),
                    output=sum(int(r["output"]) for r in seq),
                    timed_ns=sum(int(r["ns"]) for r in seq))
    count = dict(unique=totals(list(calls.values())), logical=totals(rows))
    (root/"charges.json").write_text(json.dumps(count, indent=2)+"\n")
    print("Verified unique and logical charges", count, flush=True)
    def array(field):
        return np.asarray([[float(index[i,p][field]) for p in names] for i in range(n)])
    em = array("em")
    f1 = array("f1")
    hit = array("hits")
    inp, out = array("input"), array("output")
    period = array("ns") / 1e6
    indicators = {"em":em, "f1":f1, "input":inp, "output":out, "tokens":inp+out,
                  "ms":period, "complete":(hit==2).astype(float), "recall":hit/2}
    # Every pair of methods gets the same draw of question IDs.
    gen = np.random.default_rng(733019)
    draws = gen.multinomial(n, np.full(n, 1/n), size=5000).astype(float) / n
    resampled = {name:draws@x for name, x in indicators.items()}
    def bounds(row, col, mean, replicates):
        low, high = np.percentile(replicates, [2.5, 97.5])
        row[col] = float(mean)
        row[col+"_lo"], row[col+"_hi"] = float(low), float(high)
    summary = []
    for j, p in enumerate(names):
        row = dict(policy=p, n=n, em_count=int(em[:,j].sum()),
                   complete_count=int((hit[:,j]==2).sum()),
                   empty=int(array("empty")[:,j].sum()), capped=int(array("capped")[:,j].sum()),
                   input_sum=int(inp[:,j].sum()), output_sum=int(out[:,j].sum()),
                   ns_sum=sum(int(index[i,p]["ns"]) for i in range(n)),
                   p50_ms=float(np.median(period[:,j])), p95_ms=float(np.percentile(period[:,j],95)))
        for name, values in indicators.items():
            bounds(row, name, values[:,j].mean(), resampled[name][:,j])
        summary.append(row)
        print(p, *(f"{name}={row[name]:.5g}" for name in ("em","f1","input","output","ms")),
              "capped", row["capped"], flush=True)
    write_csv(root / "summary.csv", summary)
    paired = []
    for a, b in itertools.combinations(range(len(names)), 2):
        row = dict(left=names[a], right=names[b], n=n,
                   same=sum(index[i,names[a]]["prompt"]==index[i,names[b]]["prompt"] for i in range(n)),
                   wins=int((em[:,a]>em[:,b]).sum()), losses=int((em[:,a]<em[:,b]).sum()))
        for name, values in indicators.items():
            bounds(row, name, (values[:,a]-values[:,b]).mean(),
                   resampled[name][:,a]-resampled[name][:,b])
        paired.append(row)
    write_csv(root / "paired.csv", paired)
    print("PASS reader accounting", len(rows), "logical rows,", len(paired), "paired contrasts")


if __name__ == "__main__":
    summarize(Path(sys.argv[1] if len(sys.argv)>1 else "results/qa"))
