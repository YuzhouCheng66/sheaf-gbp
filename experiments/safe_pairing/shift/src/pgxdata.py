"""Blind xRouteBench conversion. Run from relay/ after pgxget.py and pgdata.py.

Keep test labels, billing, and votes in separate files. A vote of -1 denotes
an attempted call with an invalid response, not an unpurchased expert.
Prices are the dataset snapshot in USD per million tokens. Reported token
counts can include tokenizer estimates and times are historical API times.
"""
from collections import Counter, defaultdict
from pathlib import Path
import ast
import hashlib
import json
import math
import re
import string

import numpy as np
import pyarrow.parquet as pq

BASE = Path("private/pg")
RAW = BASE / "xroute"
OUT = BASE / "fixed"
RESULT = Path("results/shift")
DOMAINS = {"gx": "llmrouter_generic", "ts": "timeseries"}
COMMON = ["task_name", "query", "metric", "choices", "ground_truth"]
EXTRA = ["model_name", "response", "input_tokens", "output_tokens",
         "token_num", "response_time"]


def check(ok, *details):
    if not ok:
        raise ValueError(details)


def stem_hash(query):
    # Exactly pgdata.H, without importing the side-effecting script.
    text = "pg.181226|" + " ".join(query.lower().split())
    return hashlib.sha256(text.encode()).hexdigest()


def rows(folder, split, columns):
    path = RAW / folder / (split + ".parquet")
    for batch in pq.ParquetFile(path).iter_batches(
            batch_size=1024, columns=columns, use_threads=False):
        yield from batch.to_pylist()


def prices():
    fields = ["model_name", "input_price_per_1m", "output_price_per_1m"]
    records = list(rows("llm_candidates", "train", fields))
    costs = {r["model_name"]: (r[fields[1]], r[fields[2]]) for r in records}
    check(len(costs) == len(records) == 18, "expected 18 distinct endpoints")
    check(all(math.isfinite(p) and p > 0 for pair in costs.values() for p in pair),
          "invalid price")
    return dict(sorted(costs.items()))


def bill(row, rate, audit):
    sec, total = row["response_time"], row["token_num"]
    inp, out = row["input_tokens"], row["output_tokens"]
    if sec is None or not math.isfinite(sec) or sec <= 0:
        sec = math.nan
    known = (inp is not None and out is not None and math.isfinite(inp)
             and math.isfinite(out) and inp > 0 and out >= 0)
    if known:
        usd = (inp * rate[0] + out * rate[1]) / 1e6
        if total != inp + out:
            audit["total_disagrees_with_components"] += 1
    else:
        usd = math.nan
    if total is None or not math.isfinite(total) or total <= 0:
        total = inp + out if known else math.nan
    return sec, total, usd


def earlier_sets():
    groups = {}
    for panel in ("mmA", "mmX", "tqA", "tqX"):
        with np.load(OUT / (panel + ".npz"), allow_pickle=False) as data:
            groups[panel] = set(data["group"].tolist())
    return groups


def include(domain, row):
    if domain == "ts":
        return row["metric"] == "mc"
    return row["metric"] == "em_mc" and row["task_name"] not in {
        "natural_qa", "trivia_qa", "squad", "boolq"}


def options(row):
    choices = row["choices"]
    if isinstance(choices, str):
        try:
            choices = json.loads(choices)
        except json.JSONDecodeError:
            choices = ast.literal_eval(choices)
    if isinstance(choices, dict):
        text = choices["text"]
        labels = choices.get("labels", choices.get("label"))
    else:
        text, labels = choices, None
    check(isinstance(text, (list, tuple)) and 2 <= len(text) <= 26,
          "invalid choice list", row["task_name"])
    if labels is None:
        labels = string.ascii_uppercase[:len(text)]
    labels = tuple(str(c).strip().upper() for c in labels)
    check(len(text) == len(labels) == len(set(labels)),
          "invalid option labels", row["task_name"])
    return labels, tuple(str(value) for value in text)


def vote(domain, response, labels):
    """No gold, performance, ID, latency or token data enters the parser."""
    text = (response or "").strip()
    if not text or text.startswith(("ERROR", "API Error")):
        return -1
    # LLMRouter llmrouter/utils/evaluation.py, mc_remove for em_mc.
    # Its benchmark_pipeline directly replays scores. For the separate TS
    # prompt (paper App. F) accept a leading option or a parenthesized answer.
    bracket = re.findall(r"\(\s*([A-Za-z])\s*\)", text)
    c = bracket[-1] if bracket else ""
    if domain == "ts":
        prefix = re.match(r"^\**\s*\(?\s*([A-Za-z])(?=$|[\s*)\].,:;-])", text)
        if prefix:
            c = prefix.group(1)
    return labels.index(c.upper()) if c.upper() in labels else -1


def descriptors(row):
    task = row["task_name"]
    group = stem_hash(row["query"])
    labels, text = options(row)
    # Retain distinct option sets for repeated stems, bound to one group.
    order_key = hashlib.sha256(json.dumps([task, row["query"], labels, text],
                                         ensure_ascii=False).encode()).hexdigest()
    return order_key, task, group, labels


def read_panels(domain, split, rates):
    folder = DOMAINS[domain]
    queries = {}
    for row in rows(folder + "_queries", split, COMMON):
        if not include(domain, row):
            continue
        key, task, group, labels = descriptors(row)
        gold = str(row["ground_truth"]).strip().upper()
        check(gold in labels, "ground truth outside options", domain, split, task)
        value = (task, group, labels, labels.index(gold))
        check(queries.setdefault(key, value) == value,
              "conflicting labels for duplicate query", domain, split, task)

    panels = defaultdict(dict)
    audit = Counter()
    agreement = defaultdict(Counter)
    # Read score flags only in training, solely to check parser fidelity.
    columns = COMMON + EXTRA + (["performance"] if split == "train" else [])
    for row in rows(folder, split, columns):
        if not include(domain, row):
            continue
        key, task, group, labels = descriptors(row)
        check(key in queries, "routing row absent in raw queries", domain, split, task)
        check(str(row["ground_truth"]).strip().upper() == labels[queries[key][3]],
              "routing and query labels disagree", domain, split, task)
        name = row["model_name"]
        check(name in rates, "unknown endpoint", domain, split, name)
        if name in panels[key]:
            # Stable file order. Do not select repeats by output, gold or cost.
            audit["repeated_query_model_rows_skipped"] += 1
            continue
        x = vote(domain, row["response"], labels)
        panels[key][name] = (x, *bill(row, rates[name], audit))
        if split == "train":
            agreement[task]["calls"] += 1
            agreement[task]["score_mismatches"] += int(
                (x == queries[key][3]) != row["performance"])
    check(len(queries) > 0 and panels.keys() == queries.keys(),
          "query coverage mismatch", domain, split, len(queries), len(panels))
    check(all(len(p) == len(rates) for p in panels.values()),
          "missing model rows", domain, split)
    return queries, panels, dict(audit), dict(agreement)


def extract(domain, split, rates, earlier, excluded):
    queries, panels, audit, agreement = read_panels(domain, split, rates)
    keys = sorted(key for key, value in queries.items() if value[1] not in excluded)
    check(len(keys) > 0, "empty split", domain, split)
    task, group, labels, y = zip(*(queries[key] for key in keys))
    k = np.array(list(map(len, labels)), dtype=np.int16)
    matrix = np.array([[panels[key][m] for m in rates] for key in keys])
    x = matrix[:, :, 0].astype(np.int16)
    features = dict(x=x, group=np.array(group), task=np.array(task), k=k,
                    names=np.array(list(rates)))
    bill_data = {name: matrix[:, :, j] for j, name in enumerate(("sec", "tok", "usd"), 1)}
    summary = dict(n=len(keys), groups=len(set(group)), removed=len(queries)-len(keys),
                   audit=audit, tasks={})
    if split == "train":
        summary["parser_check_before_group_exclusion"] = agreement
    for name in sorted(set(task)):
        mask = features["task"] == name
        groups = set(features["group"][mask].tolist())
        costs = {metric: int((~np.isfinite(v[mask])).sum()) for metric, v in bill_data.items()}
        summary["tasks"][name] = dict(
            n=int(mask.sum()), groups=len(groups), k=Counter(map(str, k[mask])),
            invalid=int((x[mask] == -1).sum()), missing=costs,
            shared_normalized_stems={p: len(s & groups) for p, s in earlier.items()})
    return features, np.array(y, dtype=np.int16), bill_data, summary


def write(outputs, report):
    # All validation is complete before creating any output.
    metadata = RESULT / "pg-xpanel.json"
    manifest = RESULT / "pg-xinput.sha256"
    paths = [OUT / (name + ".npz") for name in outputs] + [metadata]
    for path in paths + [manifest]:
        check(not path.exists(), "refusing to overwrite", path)
    for name, arrays in outputs.items():
        with (OUT / (name + ".npz")).open("xb") as f:
            np.savez(f, **arrays)
    with metadata.open("x") as f:
        json.dump(report, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
    with manifest.open("x") as f:
        for path in paths:
            print(hashlib.sha256(path.read_bytes()).hexdigest(), "", path, file=f)


def main():
    rates, earlier = prices(), earlier_sets()
    outputs = {}
    report = dict(names=list(rates), price_per_million_in_out=rates,
                  groups="pgdata.H(query), lowercase and whitespace normalization",
                  duplicate_policy="first occurrence per exact query, option set and endpoint",
                  unavailable="NaN. No test price or timing imputation.",
                  split={})
    test_groups = set()
    for split, suffix in (("test", "X"), ("train", "A")):
        for domain in DOMAINS:
            name = domain + suffix
            features, y, bills, detail = extract(
                domain, split, rates, earlier, test_groups if split == "train" else set())
            if split == "test":
                test_groups.update(features["group"].tolist())
                outputs[domain + "Y"] = dict(y=y)
            else:
                features["y"] = y
                check(not test_groups.intersection(features["group"]), "group leakage")
            outputs[name] = features
            outputs[name + "-bill"] = bills
            report["split"][name] = detail
            print(name, json.dumps(detail, sort_keys=True))
    write(outputs, report)


if __name__ == "__main__":
    main()
