"""Recover nine scores up to a shift with at most one faulty packet.

Run with Python 3.9 or newer. No dependencies, downloads or files needed.
Items 0..8 occupy a 3 by 3 grid in row-major order. Each packet reports
the scores of its other items minus its first item's score. The decoder
receives only those differences. Absolute scores appear in the simulator.
"""

ROWS = ((0, 1, 2), (3, 4, 5), (6, 7, 8))
COLUMNS = tuple(zip(*ROWS))
CHARTS = ROWS + COLUMNS
ITEMS = range(9)


def report(scores, chart):
    """One logical request, with the first zero omitted from the payload."""
    return tuple(scores[i] - scores[chart[0]] for i in chart[1:])


def integrate(packets, omit):
    """Propagate along the five retained charts, in the gauge score[0] = 0."""
    edges = [[] for _ in ITEMS]
    for index, (chart, values) in enumerate(zip(CHARTS, packets)):
        if index == omit:
            continue
        a = chart[0]
        for b, delta in zip(chart[1:], values):
            edges[a].append((b, delta))
            edges[b].append((a, -delta))

    scores = [None] * 9
    scores[0] = 0
    pending = [0]
    while pending:
        a = pending.pop()
        for b, delta in edges[a]:
            proposed = scores[a] + delta
            if scores[b] is None:
                scores[b] = proposed
                pending.append(b)
            elif scores[b] != proposed:
                return None  # a cycle has inconsistent differences
    if None in scores:
        raise RuntimeError("The retained charts must cover and connect all items")
    return tuple(scores)


def feasible(packets):
    """At least five of the six packets must agree with the truth."""
    if len(packets) != 6 or any(len(row) != 2 for row in packets):
        raise ValueError("Expected six packets with two differences each")
    answers = {integrate(packets, j) for j in range(6)}
    answers.discard(None)
    if not answers:
        raise ValueError("No explanation fits the global one-fault budget")
    return sorted(answers)


def recover(packets, query):
    """Query one pair only if two distinct first-round explanations survive."""
    answers = feasible(packets)
    if len(answers) == 1:
        return answers[0]

    # Gauge-independent test: removing the disputed item makes all
    # remaining pairwise differences identical, even if item 0 was disputed.
    disputed = []
    for u in ITEMS:
        others = tuple(i for i in ITEMS if i != u)
        if len({report(z, others) for z in answers}) == 1:
            disputed.append(u)
    if len(disputed) != 1:
        raise RuntimeError("Expected exactly one disputed item")
    u = disputed[0]
    pair = (0 if u != 0 else 1, u)
    fresh = query(pair)
    # Count disagreements across both rounds. Here ambiguity has already
    # spent one fault in every explanation, so the pair must be honest.
    valid = []
    for z in answers:
        errors = sum(report(z, c) != y for c, y in zip(CHARTS, packets))
        if errors + (report(z, pair) != fresh) <= 1:
            valid.append(z)
    if len(valid) != 1:
        raise ValueError("Pair check inconsistent with one-fault model")
    return valid[0]


def demo():
    low = (4, 2, 7, 0, -1, 3, 11, 1, 5)
    high = (4, 2, 7, 0, 14, 3, 11, 1, 5)
    # The middle row says "high" while the middle column says "low".
    # Exactly one packet is wrong in either world. The winners differ.
    packets = [report(high if j == 1 else low, c) for j, c in enumerate(CHARTS)]
    print("First round (item IDs -> differences)")
    for c, y in zip(CHARTS, packets):
        print(f"  {c} -> {y}")
    answers = feasible(packets)
    assert len(answers) == 2
    print("Feasible vectors with score[0] = 0")
    for z in answers:
        print(f"  {z}   winner = {z.index(max(z))}")

    for truth in (low, high):
        assert sum(report(truth, c) != y for c, y in zip(CHARTS, packets)) == 1
        requests = []

        def query(pair):
            requests.append(pair)
            return report(truth, pair)

        z = recover(packets, query)
        assert z == tuple(v - truth[0] for v in truth)
        assert requests == [(0, 4)]
        print(f"Pair (0, 4) returns {z[4]:+d}   recovered winner = {z.index(max(z))}")
    print("Each world costs 7 calls, 20 item evaluations, 13 differences, 2 rounds.")


def check():
    """Check clean data and both signs of a fault on every chart incidence."""
    truth = (4, 2, 7, 0, -1, 3, 11, 1, 5)
    target = tuple(v - truth[0] for v in truth)
    clean = [report(truth, c) for c in CHARTS]

    def never_query(_):
        raise AssertionError("Unambiguous data should need no new request")

    assert recover(clean, never_query) == target
    for j, chart in enumerate(CHARTS):
        for u in chart:
            for shift in (-15, 15):
                wrong = list(truth)
                wrong[u] += shift
                packets = clean.copy()
                packets[j] = report(wrong, chart)
                assert len(feasible(packets)) == 2
                assert recover(packets, lambda c: report(truth, c)) == target
    print("PASS clean and 36 signed single-item faults")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to enable the self-checks")
    demo()
    check()
