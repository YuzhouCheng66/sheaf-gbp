"""Align archived public Beam Retrieval decisions to the shuffled panel without exposing records.

Run from relay/. Source data, identifiers, and per-question choices stay under private/.
Outputs under results/ contain only aggregate statistics and provenance.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import re

import numpy as np
import pyarrow.parquet as pq

ROOT = Path("private")
REV = "902980bfb5bd47a963569ab9c3621fd5ae81204a"
REPO = "canghongjian/beam_retriever"
BLOB = "030c5f972311b2a1b78f756c877f633fcd6563e4"
NAME = "hotpot_pred_best_retr.json"
SOURCE = f"https://raw.githubusercontent.com/{REPO}/{REV}/results/retrieval/{NAME}"
VALID = "c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6"
POLICY = "beam_archive"


def hashbytes(b):
    return hashlib.sha256(b).hexdigest()


def read_long(paths, n):
    policies = defaultdict(dict)
    for p in paths:
        with p.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                i = int(row["i"])
                if not 0 <= i < n:
                    continue
                method = row["policy"]
                assert method and method != POLICY
                assert i not in policies[method]
                u, v = sorted([int(row["u"]), int(row["v"])])
                assert 0 <= u < v < 10
                policies[method][i] = {u, v}
    for method, table in policies.items():
        assert set(table) == set(range(n)), ("Incomplete comparison", method, len(table))
    return policies


def compare(archive, gold, paths, n):
    others = read_long(paths, n)
    if not others:
        return {}
    def hits(arm):
        return np.array([len(arm[i] & gold[i]) for i in range(n)], dtype=np.int8)
    base = hits(archive)
    draws = np.random.default_rng(92637).multinomial(n, np.full(n, 1/n), size=5000)/n
    def diff(delta):
        lo, hi = np.percentile(draws@delta, [2.5,97.5])
        return dict(mean=float(delta.mean()), lo=float(lo), hi=float(hi))
    result = {}
    for name, other in sorted(others.items()):
        a = hits(other)
        change = (a==2).astype(int) - (base==2).astype(int)
        result[name] = dict(n=n, exact=int((a==2).sum()), wins=int((change>0).sum()),
                            losses=int((change<0).sum()), em_minus_archive=diff(change),
                            recall_minus_archive=diff((a-base)/2))
        print("minus archive", name, result[name], flush=True)
    return result


def main():
    assert __debug__
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["test","confirm","target"], default="test")
    parser.add_argument("--compare", nargs="+", type=Path, default=[])
    parser.add_argument("--n", type=int, choices=[384,1536,2600], default=1536,
                        help="Use this prefix for optional paired comparison only.")
    args = parser.parse_args()
    os.umask(0o077)
    source = ROOT / NAME
    if not source.exists():
        raise FileNotFoundError("Stage the archived predictions under private/ from " + SOURCE)
    buf = source.read_bytes()
    assert len(buf) == 266580
    assert hashlib.sha1(b"blob "+str(len(buf)).encode()+b"\0"+buf).hexdigest() == BLOB
    predictions = json.loads(buf)
    assert len(predictions) == 7405
    assert all(len(p)==2 and p[0]!=p[1] and all(type(x)==int and 0<=x<10 for x in p)
               for p in predictions.values())
    raw = ROOT / "validation-00000-of-00001.parquet"
    assert hashbytes(raw.read_bytes()) == VALID
    original = pq.read_table(raw, columns=["id","question","context","supporting_facts"]).to_pylist()
    assert len(original)==7405 and set(predictions)=={r["id"] for r in original}
    by_q = defaultdict(list)
    all_em, all_f1 = [], []
    arity = Counter()
    for source_row in original:
        by_q[source_row["question"]].append(source_row)
        titles = source_row["context"]["title"]
        p = set(predictions[source_row["id"]])
        assert max(p) < len(titles)
        # The authors' dataset loader uses the original positions of supporting titles.
        g = set(source_row["supporting_facts"]["title"])
        target = {j for j,title in enumerate(titles) if title in g}
        arity[len(target)] += 1
        all_em.append(int(p==target))
        all_f1.append(2*len(p & target)/(len(p)+len(target)))
    print("Published file, full development", len(original), "EM", np.mean(all_em),
          "F1", np.mean(all_f1), "target cardinalities", dict(arity), flush=True)

    panel = [json.loads(s) for s in (ROOT / (args.split+".jsonl")).read_text().splitlines()]
    keys = [json.loads(s) for s in (ROOT / (args.split+"key.jsonl")).read_text().splitlines()]
    assert len(panel)==len(keys)==(2600 if args.split=="target" else 1536)
    archive, gold, used = {}, {}, set()
    for i, (example,key) in enumerate(zip(panel,keys)):
        docs = [tuple(d) for d in example["docs"]]
        q = example["q"]
        uid = hashbytes(" ".join(re.findall("[a-z0-9]+", q.lower())).encode())
        assert uid == key["uid"] and len(set(docs))==len(docs)==10
        # Resolve the ID without the answer, gold evidence, or published prediction.
        candidates = []
        for candidate in by_q.get(q, []):
            c = candidate["context"]
            original_docs = [(a,"".join(s)) for a,s in zip(c["title"],c["sentences"])]
            if Counter(original_docs) != Counter(docs):
                continue
            perm = list(range(10))
            random.Random(hashbytes(("f17_1263/"+candidate["id"]).encode())).shuffle(perm)
            if [original_docs[j] for j in perm] == docs:
                candidates.append((candidate,original_docs,perm))
        assert len(candidates)==1, ("Unresolved or ambiguous source row", i, len(candidates))
        record, raw_docs, perm = candidates[0]
        assert record["id"] not in used
        used.add(record["id"])
        indices = predictions[record["id"]]
        reformatted = {docs.index(raw_docs[j]) for j in indices}
        assert reformatted=={perm.index(j) for j in indices} and len(reformatted)==2
        archive[i] = reformatted
        relevant = set(record["supporting_facts"]["title"])
        gold[i] = {j for j,d in enumerate(docs) if d[0] in relevant}
        assert len(gold[i])==2 and gold[i]==set(key["gold"])
        assert (archive[i]==gold[i]) == ({raw_docs[j][0] for j in indices}==relevant)

    path = ROOT / ("paired-"+args.split+".csv")
    with path.open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["i","policy","u","v"])
        for i, a in archive.items():
            w.writerow([i,POLICY,*sorted(a)])
    def statistics(ids):
        hits = [len(archive[i]&gold[i]) for i in ids]
        n = len(hits)
        return dict(n=n, exact=hits.count(2), em=hits.count(2)/n, recall=sum(hits)/(2*n))
    subsets = dict(panel=statistics(range(len(panel))), reader=statistics(range(384)))
    for kind in sorted({x["kind"] for x in keys}):
        subsets[kind] = statistics([j for j,k in enumerate(keys) if k["kind"]==kind])
    report = dict(policy=POLICY, split=args.split, source=SOURCE, revision=REV, blob=BLOB,
                  prediction_sha256=hashbytes(buf), validation_sha256=VALID, mapped=len(used),
                  full_development=dict(n=len(original),exact=sum(all_em),em=float(np.mean(all_em)),
                                        f1=float(np.mean(all_f1)), gold_counts=dict(arity)),
                  panels=subsets, paired=compare(archive,gold,args.compare,args.n))
    out = Path("results") / ("paired-"+args.split+".json")
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print("PASS aligned", POLICY, subsets, "private selector CSV", path, flush=True)


if __name__ == "__main__":
    main()
