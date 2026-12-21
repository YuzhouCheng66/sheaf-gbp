"""Offline finite-alphabet checks. Run python3 -B check_digital.py.

Rebuild every tree cut, the code's integer maps and the packet widths without
importing the simulation or a numerical library. Verify the recorded summaries
against the archived fold-0 reference. Raw SARCOS examples, bytes on the wire
and the simulation's endpoint arrays are not in the archive.
"""
from itertools import combinations, product
from math import isfinite, prod
from statistics import mean, median

from check_followups import HERE, check


BITS = (8, 12, 16, 20, 24)
BATCHES = (1, 8, 32, 128)
ACTIVE = {0, 1, 2, 3}
NODES = set(range(7))
EDGES = ((0, 4), (0, 5), (0, 6), (1, 4), (1, 5), (2, 4), (2, 6), (3, 5), (3, 6))
FIXED = ((0, 4), (0, 5), (0, 6), (1, 4), (2, 4), (3, 5))
HEADER = 16


def tree_cuts():
    """Key each directed link by the size and active count of its tail side."""
    out = {}
    for tree in combinations(EDGES, 6):
        adj = {i: set() for i in NODES}
        for u, v in tree:
            adj[u].add(v)
            adj[v].add(u)

        def reach(src, skip=None):
            found, todo = {src}, [src]
            while todo:
                u = todo.pop()
                for v in adj[u] - found:
                    if (u, v) != skip:
                        todo.append(v)
                        found.add(v)
            return found

        if reach(0) != NODES:
            continue
        cuts = {}
        for u, v in tree:
            a, b = reach(u, (u, v)), reach(v, (v, u))
            assert a == NODES - b
            cuts[u, v] = len(a), len(a & ACTIVE)
            cuts[v, u] = len(b), len(b & ACTIVE)
        out[tree] = cuts
    assert len(out) == 50 and FIXED in out
    return out


def code_alphabets(q):
    """Independent integer coefficient check for one of three precision pairs.

    Columns order a1,d1,a2,d2,a3,d3. Leaves have [0,q] inputs. At a relay the
    two incoming rows sum, then the root adds the common third relay to each
    of the first two. Natural coordinates follow FIXED.
    """
    rows = {
        (1, 4): (1, 0, 0, 0, 0, 0),
        (1, 5): (0, 1, 0, 0, 0, 0),
        (2, 4): (0, 0, 1, -1, 0, 0),
        (2, 6): (0, 0, 0, 1, 0, 0),
        (3, 5): (0, 0, 0, 0, -1, 1),
        (3, 6): (0, 0, 0, 0, 1, 0),
    }

    def add(a, b):
        return tuple(x + y for x, y in zip(a, b, strict=True))

    def alphabet(coeff):
        assert set(coeff) <= {-1, 0, 1}
        return 1 + q * sum(map(abs, coeff))

    parents = {1: 4, 2: 4, 3: 5}
    sizes = {}
    for (i, j), vector in rows.items():
        assert all(c == 0 or k // 2 + 1 == i for k, c in enumerate(vector))
        h = (q + 1)**3 if parents[i] == j else 1
        sizes[i, j] = h * alphabet(vector)**3
    relays = {}
    for j in (4, 5, 6):
        relays[j] = add(*(v for (_, dst), v in rows.items() if dst == j))
        members = 1 + sum(k == j for k in parents.values())
        sizes[j, 0] = (1 + members*q)**3 * alphabet(relays[j])**3
        sizes[0, j] = (1 + (7-members)*q)**3 * (1 + 4*q)**6
    assert add(relays[4], relays[6]) == (1, 0, 1, 0, 1, 0)
    assert add(relays[5], relays[6]) == (0, 1, 0, 1, 0, 1)
    for i, parent in parents.items():
        # Subtract the local input modulo 1+3q to recover the outside sum.
        sizes[parent, i] = (1 + 6*q)**3 * (1 + 3*q)**6
    assert len(sizes) == 15
    return sizes


def widths(sizes, frames):
    # Smallest w for which 2**w >= alphabet_size**frames, including powers of 2.
    return {arc: (size**frames - 1).bit_length() for arc, size in sizes.items()}


def payload(bits):
    return (bits + 7) // 8


def trace(record, expected):
    got = {}
    for src, dst, bits, size in record["trace"]:
        assert tuple(sorted((src, dst))) in EDGES and (src, dst) not in got
        assert size == HEADER + payload(bits)
        got[src, dst] = bits
    assert got == expected
    assert record["bits"] == sum(got.values())
    assert record["bytes"] == sum(p[3] for p in record["trace"])
    times = record["trials_us"]
    assert len(times) == 9 and all(t > 0 and isfinite(t) for t in times)
    assert record["median_us"] == median(times)


def packets(data):
    trees = tree_cuts()
    assert len(data) == 20
    assert {(row["b"], row["B"]) for row in data} == set(product(BITS, BATCHES))
    wins = [0, 0, 0]
    print("b B tree_bits code_bits tree_bytes code_bytes saved_bytes tree_us code_us")
    for row in data:
        b, B = row["b"], row["B"]
        q = 2**b - 1
        tree, code = row["tree"], row["code"]
        frontier = []
        # With outside inputs fixed, each coordinate sum takes all values
        # 0..k*q. Multiply cardinalities across fields and independent frames.
        natural, precision = [], []
        for edges, cuts in trees.items():
            sizes = {e: (1+k*q)**3 * (1+j*q)**6 for e, (k, j) in cuts.items()}
            direction = widths(sizes, B)
            assert len(direction) == 12
            frontier.append([sum(direction.values()), sum(map(payload, direction.values()))])
            natural.append(prod(1+k*q for k, _ in cuts.values()))
            precision.append(prod(1+j*q for _, j in cuts.values()))
            if edges == FIXED:
                trace(tree, direction)
        assert row["tree_frontier"] == frontier
        assert tree["bits"] == min(z[0] for z in frontier)
        assert tree["bytes"] == 12*HEADER + min(z[1] for z in frontier)
        trace(code, widths(code_alphabets(q), B))

        # Extension limited to packing independent partial sums. Even if
        # each scalar uses its own tree, the product of all arc alphabets is
        # at least this large. Any extra directed arc costs a 13th header.
        # If only 12 arcs are used, they are one bidirected spanning tree.
        pooled = min(natural)**(3*B) * min(precision)**(6*B)
        assert payload((pooled - 1).bit_length()) + 13*HEADER > tree["bytes"]
        saved = tree["bytes"] - code["bytes"]
        for i, key in enumerate(("bits", "bytes", "median_us")):
            wins[i] += code[key] < tree[key]
        print(b, B, tree["bits"], code["bits"], tree["bytes"], code["bytes"], saved,
              tree["median_us"], code["median_us"])
    print("Lower coded bits, total bytes, median reference time out of 20", *wins)


def sarcos(data):
    previous = check("batch")["batch0"]
    n, rows = data["n"], data["layouts"]
    assert previous["fold"] == 0 and n == previous["test"] == 4449
    assert len(data["ranges"]) == 9 and all(v > 0 and isfinite(v) for v in data["ranges"])
    reference = {tuple(x["roles"]): x["test"][15] for x in previous["layouts"]}
    assignments = {tuple(group) + tuple(sorted(NODES - set(group)))
                   for group in combinations(range(7), 4)}
    assert {tuple(x["layout"]) for x in rows} == set(reference) == assignments
    assert len(rows) == len(assignments) == 35
    for row in rows:
        assert abs(row["exact_mse"] - reference[tuple(row["layout"])]) < 1e-14
        assert [v["bits"] for v in row["levels"]] == list(BITS)
    total = n * len(rows)
    print("SARCOS rows per layout", n, "layouts", len(rows), "exact MSE",
          mean(x["exact_mse"] for x in rows))
    for field, count in (("b_clips", 7*3), ("x_clips", 4*6)):
        assert all(0 <= x[field] <= count*n for x in rows)
        clips = sum(x[field] for x in rows)
        print(field, clips, "/", total*count, "fraction", clips / (total*count))
    print("bits invalid minimum_eigenvalue mean_mse mean_kl max_kl")
    for i, bits in enumerate(BITS):
        values = [x["levels"][i] for x in rows]
        for x in values:
            assert x["invalid"] == 0 and isfinite(x["minimum"]) and x["minimum"] > 0
            assert 0 <= x["kl"] <= x["kl_max"] and isfinite(x["kl_max"])
            assert 0 <= x["mse"] and isfinite(x["mse"])
        print(bits, sum(x["invalid"] for x in values), min(x["minimum"] for x in values),
              mean(x["mse"] for x in values), mean(x["kl"] for x in values),
              max(x["kl_max"] for x in values))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    inputs = (HERE / "digital" / "inputs.sha256").read_text().splitlines()
    assert {x.split()[1] for x in inputs} == {
        "batch_replay.py", "digital.py", "real_data.py", "digital.pbs"}
    archive = check("digital")["digital"]
    packets(archive["packets"])
    sarcos(archive["sarcos"])
