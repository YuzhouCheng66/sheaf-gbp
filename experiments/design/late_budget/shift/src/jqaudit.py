"""Post-freeze JudgeFolio audit on 29 tasks with publicly released labels.

From relay/ with PYTHONPATH=private/jq/repo/code run
python3 -B shift/src/jqaudit.py audit

The author functions and their recovered-label convention are unchanged.
The additional metric uses the public majority label even when the recovered
class is -1. The author's Dawid-Skene fit is transductive: it sees the vote
vectors of the evaluation items, but clamps only labels from the chosen pool.
"""
import argparse
import json
from time import perf_counter

import numpy as np
from judgefolio import evaluate as JE, metrics as MX, selection as SEL
from jqauthor import CONST, DATA, GOLD, HISTORY, JD, JP, P, metadata, require, save

DEST = P / "author"
BUDGETS = [25, 100]
SELECTIONS = ("entropy", "random")
N_SPLITS = 20


def split_data(task, seed):
    parts = SEL.make_splits(task.cluster, task.entropy, seed["split"], N_SPLITS)
    require(parts is not None and len(parts) == N_SPLITS, "unexpected split count", task.name)
    arrays = dict(methods=np.array(JE.METHODS), budgets=np.array(BUDGETS),
                  split_seed=seed["split"], tie_seed=seed["tie"])
    for i, part in enumerate(parts):
        ev, pool = part["ev"], part["seq"]
        require(not np.intersect1d(task.cluster[ev], task.cluster[pool]).size,
                "cluster overlap", task.name, i)
        require(np.array_equal(np.sort(np.r_[ev, pool]), np.arange(task.n_items))
                and np.array_equal(np.sort(part["rseq"]), np.sort(pool))
                and len(pool) == part["pool"], "invalid author split", task.name, i)
        for key in ("ev", "seq", "rseq"):
            arrays[f"{key}_{i}"] = part[key]
    return parts, arrays


def evaluate(task, prior, seed, nu):
    parts, arrays = split_data(task, seed)
    records = []
    require(np.all(task.gold >= 0) and np.all(task.gold < task.Kc),
            "invalid public gold", task.name)
    for selection in SELECTIONS:
        start = perf_counter()
        result = JE.evaluate_task(task, prior, nu, seed["split"], seed["tie"],
                                  budgets=BUDGETS, n_splits=N_SPLITS,
                                  selection=selection, keep_weights=True)
        elapsed = perf_counter() - start
        require(result is not None and result["methods"] == JE.METHODS
                and result["budgets"] == BUDGETS, "author output changed", task.name)
        weights = result["weights"]
        require(weights.shape == (20, 2, 7, 30), "weight dimensions", task.name)
        arrays[selection] = weights
        for i, part in enumerate(parts):
            ev = part["ev"]
            require(result["pool"][i] == part["pool"], "pool mismatch", task.name, i)
            known = task.y[ev] >= 0
            for b, budget in enumerate(BUDGETS):
                require(result["k"][i, b] == budget, "budget mismatch")
                order = part["seq"] if selection == "entropy" or budget == part["pool"] else part["rseq"]
                feasible = part["pool"] >= budget
                arrays[f"{selection}_labeled_{i}_{budget}"] = (
                    order[:budget] if feasible else np.empty(0, dtype=int))
                W = weights[i, b]
                # Scoring begins after author weights are final for this task.
                # Replaying the original scorer also verifies the saved indices.
                S, A, E = MX.evaluate_weights(W, task.R[ev], task.M[ev],
                                              task.V[ev], task.y[ev], task.Kc)
                for key, values in (("sharpe", S), ("accuracy", A), ("n_eff", E)):
                    np.testing.assert_allclose(values, result[key][i, b], atol=1e-12,
                                               rtol=1e-12, equal_nan=True)
                full = np.full(len(W), np.nan)
                valid = np.isfinite(W).all(axis=1)
                if valid.any():
                    full[valid] = MX.weighted_majority_accuracy(
                        W[valid], task.V[ev], task.gold[ev], task.Kc)
                for j, method in enumerate(JE.METHODS):
                    records.append(dict(
                        task=task.name, family=task.family, source_unit=task.source_unit,
                        split=i, budget=budget, selection=selection, method=method,
                        pool=part["pool"], n_eval=len(ev), n_recovered=int(known.sum()),
                        n_unknown=int((~known).sum()), eligible=int(feasible),
                        accuracy=result["accuracy"][i, b],
                        sharpe=result["sharpe"][i, b], n_eff=result["n_eff"][i, b],
                        accuracy_gold=full[j],
                        uses_unlabeled_eval_votes=int(method == "Dawid-Skene"),
                        evaluation_s_task_selection=elapsed))
    return records, arrays


def audit():
    rows, _, targets = metadata()
    history = json.loads(HISTORY.read_bytes())
    require(set(history) == {t["task"] for t in targets}, "prior task list mismatch")
    labels, overrides = JD.read_labels(DATA), JD.read_overrides(DATA)
    seeds = JP.load_protocol()["seeds"]
    nu = CONST.calibrated(GOLD)["nu"]
    records, outputs = [], {}
    for row in targets:
        name = row["task"]
        task = JD.load_task(name, GOLD, DATA, None, rows, labels, overrides)
        require(task.split == "test" and task.n_items == row["n_items_majority"],
                "unexpected test shape", name)
        prior = dict(history[name])
        prior["g"] = np.array(prior["g"], dtype=float)
        require(prior["g"].shape == (30,), "wrong historical prior", name)
        scores, outputs[name] = evaluate(task, prior, seeds[name], nu)
        records.extend(scores)
        print("audited", name, len(scores), "rows", flush=True)
    require(len(records) == 29*20*2*2*7, "incomplete author audit")
    DEST.mkdir(exist_ok=True)
    for name, arrays in outputs.items():
        with (DEST / (name + ".npz")).open("xb") as f:
            np.savez(f, **arrays)
    save("author", records)
    print("Author audit rows", len(records), "Dawid-Skene uses unlabeled held-out votes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", nargs="?", default="audit", choices=("audit",))
    parser.parse_args()
    audit()
