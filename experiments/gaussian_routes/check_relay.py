"""Check the three archived seven-rank runs and print JSON summaries.

python3 -B check_relay.py --full    # include all 24 configurations
Standard library only. Recompute packet accounting and timing summaries from
traces. Numerical errors are archived validation maxima. Raw posterior tensors,
transport headers and the internals of native Allreduce are unavailable.
"""
import argparse
from collections import Counter
from itertools import product
import json
from math import isclose, isfinite
from statistics import median, quantiles
from check_followups import HERE, check

HOSTS = {"root_leaves": [0, 1, 1, 1, 0, 0, 0], "root_relays": [0, 0, 0, 0, 1, 1, 1]}
# Parent relay for each of leaves 4,5,6 in one period of the public schedule.
TREES = ((2, 1, 2), (3, 3, 1), (3, 3, 2), (2, 1, 1), (3, 1, 1), (2, 3, 2))
CASES = list(product((3, 6, 16), (1, 64, 512, 2048), HOSTS))
SCOPES = ("messages", "posterior")
METRICS = ("application_bytes", "peak_bidirectional_link_bytes", "interhost_bytes")
EXAMPLES = {(3, 1, "root_leaves"), (6, 2048, "root_leaves"),
            (16, 2048, "root_leaves"), (16, 2048, "root_relays")}


def expected(r, B, method):
    """Derive (phase, natural, precision) counts independently for every arc."""
    t = r * (r + 1) // 2
    cycle = TREES if method == "rotating" else TREES[:1]
    q, rem = divmod(B, len(cycle))
    counts = [(tree, q + (i < rem)) for i, tree in enumerate(cycle)]
    coded = method.startswith("coded")
    tails = B * (t % 2) if method == "coded" else (B * t) % 2
    pairs = (B * t - tails) // 2
    arcs = {}
    for j in (1, 2, 3):
        active = sum(c for a, c in counts if j in a)
        k = pairs + tails * (j <= 2) if coded else active * t
        arcs[j, 0] = (2, B * r, k)
        arcs[0, j] = (3, B * r, B * t)
        for i in (4, 5, 6):
            if i == j + 3:
                continue
            frames = sum(c for a, c in counts if a[i-4] == j)
            tail_relay = 2 if i == 4 else 1
            k = pairs + tails * (j == tail_relay) if coded else frames * t
            if frames or k:
                arcs[i, j] = (1, frames * r, k)
            if frames:
                arcs[j, i] = (4, frames * r, frames * t)
    assert sum(h for _, h, _ in arcs.values()) == 12 * B * r
    assert sum(k for _, _, k in arcs.values()) == 11 * B * t - (pairs if coded else 0)
    return arcs


def traffic(case, method, rec):
    r, B, layout = case
    hosts = HOSTS[layout]
    arcs = expected(r, B, method)
    n = len(arcs)
    assert rec["packets"] == n == len(rec["packet_trace"])
    link, remote, phase = Counter(), Counter(), Counter()
    nh = nk = peak = 0
    for src, dst, p, bits, batch, h, k, size in rec["packet_trace"]:
        assert bits == 64 and batch == B and size == 16 + 8 * (h + k)
        assert (p, h, k) == arcs.pop((src, dst))
        a, b = sorted((src, dst))
        link[f"{a}-{b}"] += size
        peak = max(peak, size)  # at most one packet on each directed arc
        phase[str(p)] += size
        if hosts[src] != hosts[dst]:
            remote[f"{hosts[src]}->{hosts[dst]}"] += size
        nh += h
        nk += k
    assert not arcs
    assert nh == rec["natural_scalars"] and nk == rec["precision_scalars"]
    assert rec["header_bytes"] == 16 * n and rec["payload_bytes"] == 8 * (nh + nk)
    assert rec["application_bytes"] == sum(link.values()) == 16 * n + 8 * (nh + nk)
    assert rec["physical_link_bytes"] == dict(link)
    assert rec["peak_bidirectional_link_bytes"] == max(link.values())
    assert rec["peak_directed_link_bytes"] == peak
    assert rec["interhost_direction_bytes"] == dict(remote)
    assert rec["interhost_bytes"] == sum(remote.values())
    assert rec["phase_bytes"] == dict(phase)


def verify(folder, errors):
    assert sorted(x.split()[1] for x in (HERE / folder / "inputs.sha256").read_text().splitlines()) == [
        "cyclic.pbs", "relay_mpi.py"]
    data = check(folder)
    assert list(data) == ["relay_mpi"]
    doc = data["relay_mpi"]
    assert (doc["seed"], doc["workers"], doc["hosts"], doc["repeats"], doc["warmup"]) == (
        937113, 7, 2, 25, 3)
    assert doc["mpi"] == ["Open MPI", [4, 1, 5]] and doc["numpy"] == "1.25.1"
    placement = {}
    for layout, host in HOSTS.items():
        ranks, hosts = doc["role_placements"][layout]
        assert hosts == host and sorted(ranks) == list(range(7))
        for rank, group in zip(ranks, hosts, strict=True):
            assert placement.setdefault(rank, group) == group
    runs = {}
    for row in doc["runs"]:
        r, B = row["rank"], row["batch"]
        case = r, B, row["layout"]
        assert case in CASES and case not in runs
        assert row["seed"] == 937113 + 100000 * r + 10 * B
        methods = {"tree", "rotating", "coded"}
        if r == 6 and B > 1:
            methods.add("coded_batch")
        assert set(row["traffic"]) == methods
        for name, rec in row["traffic"].items():
            traffic(case, name, rec)
        if B == 1:
            assert row["traffic"]["tree"] == row["traffic"]["rotating"]
        methods.add("allreduce")
        assert set(row["max_abs"]) == methods
        for err in row["max_abs"].values():
            assert set(err) == set(errors)
            for key, value in err.items():
                assert 0 <= value < 4e-15
                errors[key] = max(errors[key], value)
        for scope in SCOPES:
            assert set(row[scope]) == methods
            for times in row[scope].values():
                arr = times["trials_us"]
                assert len(arr) == 25 and all(isfinite(x) and x > 0 for x in arr)
                assert times["p50_us"] == median(arr)
                assert isclose(times["p95_us"], quantiles(arr, n=20, method="inclusive")[-1],
                               rel_tol=1e-12)
        runs[case] = row
    assert set(runs) == set(CASES)
    return runs


def winner(values):
    return "+".join(sorted(m for m, x in values.items() if x == min(values.values())))


def summarize(full=False):
    errors = dict.fromkeys(("aggregate", "mean", "covariance"), 0.)
    jobs = [verify(folder, errors) for folder in ("rc1", "rc2", "rc3")]
    wins, consistency = {}, {}
    examples = []
    for case in CASES:
        rows = [job[case] for job in jobs]
        trace = rows[0]["traffic"]
        assert all(row["traffic"] == trace for row in rows)
        info = dict(rank=case[0], batch=case[1], layout=case[2])
        for metric in METRICS:
            info[metric] = {m: rec[metric] for m, rec in trace.items()}
            wins.setdefault(metric, Counter())[winner(info[metric])] += 1
        for scope, percentile in product(SCOPES, ("p50_us", "p95_us")):
            label = f"{scope}_{percentile}"
            vals = {m: median(row[scope][m][percentile] for row in rows) for m in rows[0][scope]}
            info[label] = {m: round(value, 3) for m, value in vals.items()}
            wins.setdefault(label, Counter())[winner(vals)] += 1
            # Per-allocation comparisons retain the pairing that the marginal
            # median of three quantiles discards.
            hist = consistency.setdefault(label, {})
            for method in ("coded", "coded_batch", "allreduce"):
                if method in vals:
                    count = sum(row[scope][method][percentile] < row[scope]["tree"][percentile]
                                for row in rows)
                    hist.setdefault(method, [0, 0, 0, 0])[count] += 1
            del vals["allreduce"]
            wins.setdefault(label + "_restricted", Counter())[winner(vals)] += 1
        if full or case in EXAMPLES:
            examples.append(info)
    return dict(allocations=len(jobs), configurations=len(CASES), max_abs=errors,
                summary="Median across three per-allocation quantiles. Winners use unrounded times. "
                        "A plus sign marks a tie. At batch 1 the rotating and fixed trees coincide.",
                wins=wins,
                histogram="For each method count configurations beating fixed tree in 0, 1, 2, 3 allocations",
                wins_vs_tree=consistency, rows=examples)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    print(json.dumps(summarize(parser.parse_args().full), indent=2))
