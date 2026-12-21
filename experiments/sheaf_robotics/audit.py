"""Verify deposited evidence offline with NumPy. No simulator or inference required."""
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics

import numpy as np

ROOT = Path(__file__).resolve().parent
CONTROL = ROOT / "control"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_manifest():
    names = set()
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split("  ", 1)
        assert name not in names and not Path(name).is_absolute() and ".." not in Path(name).parts
        names.add(name)
        with (ROOT / name).open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == expected, name
    assert {"README.md", "audit.py", "control/summary.json", "control/compact/episodes.npz"} <= names
    print(f"Checksums verified for {len(names)} files.")


def close(x, y):
    assert math.isclose(x, y, rel_tol=1e-10, abs_tol=1e-12), (x, y)


def check_core():
    result = read_json(ROOT / "results/compare_plain_gbp.json")
    rows = result["rows"]
    assert sum(row["batch"] for row in rows) == result["instances"] == 1248
    for k, error in result["max_error"].items():
        assert max(row["errors"][k] for row in rows) == error < 1e-10
    assert result["max_error"]["private_change_effect"] == 0


def check_mfeat():
    base = ROOT / "previous/mfeat"
    scores = read_json(base / "scores.json")["fold0"]
    with (base / "sources.csv").open(newline="") as stream:
        primary = [r for r in csv.DictReader(stream) if r["fold"] == "0"]
    for b in ("2", "4"):
        scores_by_cell = {}
        for model in ("common", "edge", "broadcast", "plus"):
            rows = [r for r in primary if r["b"] == b and r["model"] == model]
            assert len(rows) == 6
            close(statistics.mean(float(r["test"]) for r in rows), scores[b][model])
            cells = {(r["source"], dest): float(r[dest]) for r in rows for dest in
                     ("fac", "fou", "kar", "mor", "pix", "zer") if dest != r["source"]}
            assert len(cells) == 30
            close(statistics.mean(cells.values()), scores[b][model])
            scores_by_cell[model] = cells
        n = sum(scores_by_cell["common"][k] - v > 1e-12 for k, v in scores_by_cell["edge"].items())
        assert n == scores[b]["positive_pairs"]
    assert scores["2"]["positive_pairs"] == 29


def load_panels(stage, panels, arms):
    folder = CONTROL / (stage or "results")
    if stage in ("compact", "effort"):
        with np.load(folder / "episodes.npz", allow_pickle=False) as file:
            assert set(file.files) == {p + "__" + a for p in panels for a in arms}
            return {p: {a: file[p + "__" + a] for a in arms} for p in panels}
    groups = {}
    for panel in panels:
        blocks = []
        for i in range(3):
            with np.load(folder / f"{panel}_{i}.npz", allow_pickle=False) as file:
                assert set(file.files) == set(arms)
                blocks.append({arm: file[arm] for arm in arms})
        groups[panel] = {arm: np.vstack([b[arm] for b in blocks]) for arm in arms}
    return groups


def check_outcomes(arr, expected, n):
    assert len(arr) == n and np.isfinite(arr).all()
    assert np.all((arr[:, 0] > 0) & (arr[:, 0] <= 122))
    assert np.isin(arr[:, 1:3], [0, 1]).all() and np.all(arr[:, 1:3].sum(1) <= 1)
    assert n == expected["n"]
    assert int(arr[:, 1].sum()) == expected["unsafe"]
    assert int(arr[:, 2].sum()) == expected["successes"]
    assert n - expected["unsafe"] - expected["successes"] == expected["timeout"]
    close(arr[:, 2].mean(), expected["success_rate"])
    close((arr[:, 6] / arr[:, 0]).mean(), expected["mean_bits_per_tick"])
    close((arr[:, 7] / arr[:, 0]).mean(), expected["mean_packets_per_tick"])


def check_stage(stage, n, num_arms):
    doc = read_json(CONTROL / stage / "summary.json")
    table = doc["stats"]
    panels = [p["name"] for p in read_json(CONTROL / "frozen.json")["panels"]]
    arms = list(table["pooled"])
    assert len(arms) == num_arms and len(panels) == 8
    assert set(table) == set(panels) | {"pooled"}
    records = load_panels(stage, panels, arms)
    records["pooled"] = {a: np.vstack([records[p][a] for p in panels]) for a in arms}
    for panel, group in records.items():
        for arm, arr in group.items():
            check_outcomes(arr, table[panel][arm], n if panel == "pooled" else n // 8)
        if not stage:
            np.testing.assert_array_equal(group["couple"][:, :3], group["matched"][:, :3])
        if stage == "effort":
            original, selected = group["original"], group["selected"]
            shared = (original[:, 2] == 1) & (selected[:, 2] == 1)
            effort = table[panel]["selected"]["effort"]
            assert shared.sum() == effort["joint_successes"]
            saving = (original[shared, 3] - selected[shared, 3]).sum() / original[shared, 3].sum()
            close(saving, effort["force_energy"]["relative_saving"])
    if stage == "compact":
        assert doc["traffic"]["main"]["rounds"] == 8
        for arm, bits in {"single8": 96, "pc4": 240, "pc8": 480, "tree32": 2112}.items():
            assert table["main"][arm]["mean_bits_per_tick"] == bits
        effects = [records[p]["single8"][:, 2] - records[p]["pc8"][:, 2] for p in panels]
        paired = doc["paired"]["single8__pc8"]["pooled"]
        mean = float(np.mean(effects))
        se = math.sqrt(sum(d.var(ddof=1) / len(d) for d in effects)) / len(panels)
        close(mean, paired["delta"])
        close(se, paired["se"])
        close(mean - 1.96 * se, paired["interval"][0])
        close(mean + 1.96 * se, paired["interval"][1])
    print(f"{stage or 'original'}: {n} episodes per policy across {num_arms} policies verified.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run this verifier with assertions enabled.")
    check_manifest()
    check_core()
    check_mfeat()
    print("Gaussian equivalence and six-view primary results verified.")
    for stage in [("", 4608, 23), ("follow", 3072, 17), ("compact", 2048, 8), ("effort", 2048, 7)]:
        check_stage(*stage)
