"""JudgeFolio with released training tasks only, using unmodified author code.

Run from relay/ with PYTHONPATH=private/jq/repo/code. 'priors' never opens
test votes. Use 'audit' only after the independent policies are frozen.
"""
import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from judgefolio import constants as CONST, data as JD, priors as JP

P = Path("private/jq")
R = Path("results/shift")
DATA = P / "repo/data"
HISTORY = P / "priors.json"
GOLD = "majority"


def require(ok, *context):
    if not ok:
        raise ValueError(context)


def save(name, rows):
    with (R / ("jq-" + name + ".csv")).open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def metadata():
    rows = JD.read_tasks(DATA)
    train = [r for r in rows if r["split"] == "train" and r["gold_released"]]
    test = [r for r in rows if r["split"] == "test" and r["gold_released"]]
    require((len(rows), len(train), len(test)) == (232, 180, 29), "task counts")
    return rows, train, test


def priors():
    started = perf_counter()
    rows, train, targets = metadata()
    labels, overrides = JD.read_labels(DATA), JD.read_overrides(DATA)
    protocol = JP.load_protocol()
    const = CONST.calibrated(GOLD)
    records, stats = {}, []
    for row in train:
        name = row["task"]
        require(row["split"] == "train", "test access")
        t = perf_counter()
        task = JD.load_task(name, GOLD, DATA, None, rows, labels, overrides)
        require(task.n_items == row["n_items_majority"] and task.n_judges == 30,
                "training shape", name)
        stats.append(JP.task_statistics(task))
        records[name] = dict(raw_rows=row["n_items"], gold_rows=task.n_items,
                             recovered_rows=int((task.y >= 0).sum()),
                             raw_votes=row["n_items"]*task.n_judges,
                             train_votes=task.n_items*task.n_judges,
                             valid_votes=int(task.M.sum()),
                             overrides=sum(k[0] == name for k in overrides),
                             statistics_s=perf_counter()-t)
    history_s = perf_counter() - started
    totals = {k: sum(r[k] for r in records.values()) for k in next(iter(records.values()))}
    require((totals["raw_rows"], totals["gold_rows"], totals["overrides"]) ==
            (248490, 248199, 43), "released training set changed")
    out, report = {}, []
    for row in targets:
        name, family, source = row["task"], row["family"], row["source_unit"]
        start = perf_counter()
        excluded = set(protocol["excluded"].get(name, ()))
        pool = JP.training_pool(stats, name, source, excluded)
        prior = JP.make_prior(family, pool, const["b"], const["kappa0"])
        elapsed = perf_counter() - start
        require(len(pool) == prior["n_training_tasks"] and
                all(s["source_unit"] != source and s["name"] not in excluded for s in pool),
                "prior exclusion failed", name)
        out[name] = {k: v.tolist() if isinstance(v, (np.ndarray, np.generic)) else v
                     for k, v in prior.items()}
        counts = {k: sum(records[s["name"]][k] for s in pool) for k in totals}
        report.append(dict(task=name, family=family, source_unit=source,
                           n_training_tasks=len(pool),
                           n_training_sources=len({s["source_unit"] for s in pool}),
                           n_family_sources=len({s["source_unit"] for s in pool
                                                 if s["family"] == family}),
                           excluded=len(train)-len(pool), unavailable_train=17,
                           protocol_excluded=sum(s["name"] in excluded for s in stats),
                           source_excluded=sum(s["source_unit"] == source for s in stats),
                           n_judges=30, **counts, **{k: v for k, v in out[name].items()
                                                   if k not in ("g", "n_training_tasks")},
                           nu=const["nu"], prior_s=elapsed, shared_history_s=history_s))
    total_s = perf_counter() - started
    for record in report:
        record["total_s"] = total_s
    raw = json.dumps(out, allow_nan=False, indent=2)
    with HISTORY.open("x") as f:
        f.write(raw + "\n")
    save("priors", report)
    print("Released train tasks", len(train), "judges", 30, "target priors", len(out),
          "input structure", totals, "shared_history_s", history_s, "total_s", total_s)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("priors",))
    args = parser.parse_args()
    priors()
