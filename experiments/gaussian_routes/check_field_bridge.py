"""Standard-library audit of field/field_bridge.json. Add --all for every cap.

Rebuild block traffic from rooted tree cuts, optimize the archived validation
grids independently, and check the recorded test summaries. The archive has
no examples, fitted ridge paths or predictions at unused width triples.
"""
import argparse
from collections import Counter
from functools import lru_cache
from itertools import product
from math import isclose, isfinite
from statistics import mean

from check_followups import HERE, check


REGIONS = ((0, 1, 2), (3, 4, 5, 6))
B = 120
WIDTHS = range(17)
CAPS = [("peak", v) for v in (18, 24, 30, 36, 48, 60)] + [
    ("total", v) for v in (240, 360)]
OBJECTIVES = ("kl", "mse")
PRIMARY = ("peak", 24)


def valid(x):
    return isfinite(x) and x >= 0


def vector(x):
    assert len(x) == 3 and all(isfinite(a) and a > 0 for a in x)


@lru_cache(None)
def size(alphabet, frames):
    if alphabet == 1:
        return 0
    assert alphabet > 1
    # min j such that 256**j >= alphabet**frames
    states = alphabet**frames
    j = ((states-1).bit_length() + 7)//8
    assert 1 << (8*(j-1)) < states <= 1 << (8*j)
    return 128 + 8*j


@lru_cache(None)
def cuts(region, rotate):
    """Root each scheduled star at the gateway. Count descendants from leaves."""
    root = region[0]
    result = []
    for hub in (region if rotate else (root,)):
        adj = {u: [] for u in region}
        for v in region:
            if v != hub:
                adj[hub].append(v)
                adj[v].append(hub)
        order, parent = [root], {root: None}
        for v in order:
            for w in adj[v]:
                if w not in parent:
                    order.append(w)
                    parent[w] = v
        assert set(order) == set(region)
        subtree = {v: 1 for v in order}
        for v in order[:0:-1]:
            u = parent[v]
            result.append((v, u, subtree[v]))
            subtree[u] += subtree[v]
        assert subtree[root] == len(region)
    return result


def raw_symbols(b):
    levels = 2**b
    return levels**2 * (levels + 3)


@lru_cache(None)
def regional_links(rotate, joint, b, u, raw):
    result = Counter()
    for region in REGIONS:
        domain = 7 if joint else len(region)
        frames = B//len(region) if rotate else B
        for v, parent, k in cuts(region, rotate):
            if raw:
                up, down = raw_symbols(b)**k, raw_symbols(b)**(domain-k)
            else:
                up = (1 << (2*k)) * (k*(2**b-1)+1)**3
                down = 1 << (2*(domain-k) + 3*u)
            result[v, parent] += size(up, frames)
            result[parent, v] += size(down, frames)
    assert len(result) == (18 if rotate else 10)
    return result


def loads(rotate, channels, b, w, u, raw=False):
    """Each directed arc is charged all of its packets, including repeated headers."""
    result = regional_links(rotate, bool(channels), b, u, raw).copy()
    if channels:
        for src, dst, n in ((0, 3, 3), (3, 0, 4)):
            H = raw_symbols(b)**n if raw else 1 << (2*n + channels*w)
            result[src, dst] = size(H, B)
    return result


@lru_cache(None)
def price(rotate, channels, b, w, u, raw=False):
    sizes = loads(rotate, channels, b, w, u, raw).values()
    return max(sizes), sum(sizes)


def verify_links(row, expected):
    reported = {(i, j): v for i, j, v in row["links"]}
    assert len(reported) == len(row["links"]) and reported == dict(expected)
    assert row["peak"] == max(expected.values())/B
    assert row["total"] == sum(expected.values())/B
    assert row[row["axis"]] <= row["limit"]


def metrics(m, rank, exact=False):
    assert len(m["joint_mse"]) == 7 and all(valid(x) for x in m["joint_mse"])
    assert isclose(mean(m["joint_mse"]), m["mse"], rel_tol=1e-10, abs_tol=1e-13)
    assert isfinite(m["nll"]) and valid(m["kl"]) and valid(m["kl_full"])
    if rank == 3:
        assert isclose(m["kl"], m["kl_full"], abs_tol=1e-12, rel_tol=1e-10)
    if exact:
        assert m["kl"] == 0


def case_audit(case, ntest):
    s = case["rank"]
    metrics(case["test_exact"], s, True)
    metrics(case["validation_exact"], s, True)
    assert 0 <= case["max_schur_error"] < 1.e-9
    assert len(case["ranges"]) == 2
    for scales in case["ranges"]:
        assert set(scales) == {"h", "send", "mu"}
        for values in scales.values():
            vector(values)
    grid = case["validation_grid"]
    triples = list(product(WIDTHS, WIDTHS if s else (0,), WIDTHS))
    assert [tuple(x[:3]) for x in grid] == triples
    assert all(len(x) == 5 and valid(x[3]) and valid(x[4]) for x in grid)
    entries = case["evaluations"]
    needed, table = set(), {}
    plans = list(product((False, True), (False, True) if s else (True,)))
    indexed = {(r["packed"], r["project"], r["axis"], r["limit"], r["objective"]): r
               for r in case["selected"]}
    assert len(indexed) == len(case["selected"]) == len(plans)*len(CAPS)*2
    for rotate, project in plans:
        channels = s if project else 3
        prices = [price(rotate, channels, *t) for t in triples]
        for axis, limit in CAPS:
            dim = int(axis == "total")
            feasible = [i for i, p in enumerate(prices) if p[dim] <= B*limit]
            assert feasible
            for j, objective in enumerate(OBJECTIVES):
                key = rotate, project, axis, limit, objective
                record = indexed[key]
                # Index is lexicographic (b,w,u) order by the completeness check.
                i = min(feasible, key=lambda a: (grid[a][3+j], prices[a][1], prices[a][0], a))
                assert record["grid_row"] == i
                widths = triples[i]
                token = ",".join(map(str, widths))
                assert record["evaluation"] == token
                needed.add(token)
                verify_links(record, loads(rotate, channels, *widths))
                outcome = entries[token]
                metrics(outcome["test"], s)
                assert len(outcome["clips"]) == 2
                for region, clips in zip(REGIONS, outcome["clips"]):
                    bounds = (3*(len(region)-1), s, 3)
                    assert len(clips) == 3
                    for a, k, width in zip(clips, bounds, widths):
                        assert isinstance(a, int) and 0 <= a <= ntest*k*int(width > 0)
                table[key] = (record, grid[i], outcome["test"])
        if project and s:
            for (axis, limit), j in product(CAPS, range(2)):
                tail = (axis, limit, OBJECTIVES[j])
                base = table[(rotate, False, *tail)]
                projected = table[(rotate, True, *tail)]
                assert projected[1][3+j] <= base[1][3+j]
                if s == 3:
                    assert projected[1:] == base[1:] and projected[0]["links"] == base[0]["links"]
    assert needed == set(entries)
    return table


def ridge_audit(ridge):
    assert valid(ridge["local_mse"]) and valid(ridge["central_mse"])
    assert len(ridge["local_lambda"]) == 7
    assert set(ridge["local_lambda"] + [ridge["central_lambda"]]) <= {1.e-6, 1.e-4, .01, .1, 1.}
    vector(ridge["ranges"])
    grid = ridge["validation_mse"]
    assert len(grid) == len(WIDTHS) and all(valid(x) for x in grid)
    raw, observed = {}, {}
    for r in ridge["raw"]:
        rotate, axis, cap = r["packed"], r["axis"], r["limit"]
        dim = int(axis == "total")
        b = min((b for b in WIDTHS if price(rotate, 3, b, 0, 0, True)[dim] <= B*cap),
                key=lambda b: (grid[b], b))
        assert r["b"] == b and valid(r["mse"])
        verify_links(r, loads(rotate, 3, b, 0, 0, True))
        assert isclose(observed.setdefault(b, r["mse"]), r["mse"], abs_tol=1.e-12)
        raw[rotate, axis, cap] = r
    assert len(raw) == len(ridge["raw"]) == 2*len(CAPS)
    assert set(raw) == {(p, a, c) for p in (False, True) for a, c in CAPS}
    return raw


def report(doc, all_caps):
    meta = doc["metadata"]
    fold = doc["fold"]
    assert meta["name"] == "sarcos" and fold == meta["fold"]
    assert meta["n_test"] == (4449, 8897)[fold]
    assert meta["dims"] == [4]*7
    assert len(doc["mask_counts"]) == 3
    for counts, split in zip(doc["mask_counts"], ("train", "valid", "test")):
        assert len(counts) == 4 and all(isinstance(x, int) and x >= 0 for x in counts)
        assert sum(counts) == 7*meta["n_" + split]
    vector(doc["cca"])
    assert doc["cca"] == sorted(doc["cca"], reverse=True) and max(doc["cca"]) < 1 + 1.e-8
    assert len(doc["noise"]) == 2 and all(isfinite(x) and x > 0 for x in doc["noise"])
    assert len(doc["precision_span"]) == 2 and all(1 <= x <= 6 for x in doc["precision_span"])
    cases = doc["cases"]
    assert [c["rank"] for c in cases] == [0, 1, 2, 3]
    tables = [case_audit(c, meta["n_test"]) for c in cases]
    ridge = doc["ridge"]
    raw = ridge_audit(ridge)

    def best(split, start=0):
        return min(range(start, 4), key=lambda s: cases[s][split + "_exact"]["mse"])

    coupled = best("validation", 1)
    assert (best("validation"), coupled) == (doc["selected_rank"], doc["selected_coupled_rank"])
    print("SARCOS fold", fold, "CCA", *(f"{x:.5f}" for x in doc["cca"]),
          "precision spans", *doc["precision_span"])
    print("exact rank  val_MSE  test_MSE  test_KL_to_rank3")
    for s, c in enumerate(cases):
        print(f'{s:10d} {c["validation_exact"]["mse"]:.7f} {c["test_exact"]["mse"]:.7f} '
              f'{c["test_exact"]["kl_full"]:.7g}')
    print("validation winners all/coupled", best("validation"), coupled,
          "test winners (descriptive only)", best("test"), best("test", 1))
    print("ridge MSE local/central", f'{ridge["local_mse"]:.7f}', f'{ridge["central_mse"]:.7f}')
    print("plan rank tune b,w,u peak total val_KL val_MSE test_KL test_MSE test_KL_to_rank3")
    for axis, limit in CAPS if all_caps else [PRIMARY]:
        print(axis, limit)
        for rot in (False, True):
            plan = "rotate" if rot else "fixed"
            baseline = raw[rot, axis, limit]
            print(f'{plan} raw b={baseline["b"]} peak={baseline["peak"]:.3f} '
                  f'total={baseline["total"]:.3f} val_MSE={ridge["validation_mse"][baseline["b"]]:.7f} '
                  f'test_MSE={baseline["mse"]:.7f}')
            for s in (range(4) if all_caps else (coupled,)):
                for proj, tune in product((False, True) if s else (True,), OBJECTIVES):
                    r, v, t = tables[s][rot, proj, axis, limit, tune]
                    tag = "indep" if not s else ("proj" if proj else "full")
                    print(f'{plan}/{tag} {s} {tune} {r["evaluation"]} {r["peak"]:.3f} {r["total"]:.3f} '
                          f'{v[3]:.7g} {v[4]:.7f} {t["kl"]:.7g} {t["mse"]:.7f} {t["kl_full"]:.7g}')
    print("Coupled rank", coupled, "projected rotation versus fixed full / raw rotation / local ridge")
    for tune in OBJECTIVES:
        for axis in ("peak", "total"):
            limits = [c for a, c in CAPS if a == axis]
            counts = Counter()
            for limit in limits:
                key = axis, limit, tune
                target = tables[coupled][True, True, *key][2]
                fixed = tables[coupled][False, False, *key][2]
                scores = (fixed["mse"], raw[True, axis, limit]["mse"], ridge["local_mse"])
                counts["kl"] += int(target["kl"] < fixed["kl"])
                for j, score in enumerate(scores):
                    counts[j] += int(target["mse"] < score)
            print(tune, axis, "caps", len(limits), "lower KL vs fixed", counts["kl"],
                  "lower MSE", *(counts[j] for j in range(3)))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()
    names = {line.split()[1] for line in (HERE / "field" / "inputs.sha256").read_text().splitlines()}
    assert {"field_bridge.py", "real_data.py", "field_bridge.pbs"} <= names
    src = check("field")["field_bridge"]
    assert (src["frames"], src["header"], src["sites"], src["seed"]) == (B, 16, [3, 4], 439512)
    assert [r["fold"] for r in src["results"]] == [0, 1]
    for d in src["results"]:
        report(d, args.all)
