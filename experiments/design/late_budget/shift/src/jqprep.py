"""Materialize the JudgeFolio random-pool protocol without exporting held-out
gold to the decision inputs. Run from relay/ with the upstream code on PYTHONPATH.
"""
import numpy as np

from jqauthor import DATA, GOLD, JD, JP, P, metadata, require, save
from jqaudit import BUDGETS, N_SPLITS, split_data


def write(path, **data):
    require(all(not np.asarray(x).dtype.hasobject for x in data.values()),
            "object array in split", path)
    with path.open("xb") as f:
        np.savez(f, **data)


def main():
    rows, _, targets = metadata()
    labels, overrides = JD.read_labels(DATA), JD.read_overrides(DATA)
    seeds = JP.load_protocol()["seeds"]
    require(BUDGETS == [25, 100] and N_SPLITS == 20, "unexpected audit protocol")
    report = []
    for row in targets:
        name = row["task"]
        task = JD.load_task(name, GOLD, DATA, None, rows, labels, overrides)
        require(task.split == "test" and task.n_judges == 30 and
                task.n_items == row["n_items_majority"], "wrong target", name)
        parts, _ = split_data(task, seeds[name])
        # JE.evaluate_task seeds once per task/selection, then draws p values
        # per split and budget even when that budget cannot be evaluated.
        rng = np.random.default_rng(seeds[name]["tie"])
        visible, truth = P / "input" / name, P / "truth" / name
        visible.mkdir(parents=True, exist_ok=True)
        truth.mkdir(parents=True, exist_ok=True)
        for s, part in enumerate(parts):
            rseq, ev = part["rseq"], part["ev"]
            idx = rseq[:100]
            keys = {f"tie{k}": rng.random(task.n_judges) for k in BUDGETS}
            write(visible / f"{s}.npz", A=task.V[rseq], E=task.V[ev],
                  G=task.gold[idx], y=task.y[idx], R=task.R[idx], M=task.M[idx],
                  kbar=task.kbar, K=task.Kc, rseq=rseq, ev=ev, **keys)
            write(truth / f"{s}.npz", G=task.gold[ev], y=task.y[ev],
                  R=task.R[ev], M=task.M[ev])
            report.append(dict(task=name, family=task.family, source_unit=task.source_unit,
                               split=s, pool=len(rseq), n_eval=len(ev), K=task.Kc,
                               judges=task.n_judges, exposed_labels=len(idx),
                               short25=int(len(rseq) < 25), short100=int(len(rseq) < 100),
                               full25=int(len(rseq) == 25), full100=int(len(rseq) == 100)))
            if len(rseq) < 100:
                print("short pool", name, s, len(rseq), flush=True)
    require(len(report) == 29*20, "split count")
    save("splits", report)
    print("split count", len(report), "smallest pool", min(d["pool"] for d in report),
          "under 100", sum(d["short100"] for d in report),
          "exactly 100", sum(d["full100"] for d in report))


if __name__ == "__main__":
    main()
