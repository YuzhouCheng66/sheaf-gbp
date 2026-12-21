"""Exact communication-tree design on a complete graph.

For an edge parent -> child of a tree rooted at s, let B contain the child
and all its descendants. Charge cost[sum(1 << i for i in B)] once. Masks
use the original vertex numbers, even if s != 0. The degree limit, when
given, counts undirected incident edges, including a nonroot's parent.

Let H(B) be the minimum for a branch spanning B including its attachment
edge, and F(S,k) the minimum for a forest on S attached to one parent with
at most k available slots. On the complete graph the parent identity drops
out. With maximum degree d, the recurrences are

    H(B)   = cost[B] + min_{i in B} F(B minus {i}, d-1)
    F(S,k) = min_{B subset S containing min(S)} H(B) + F(S minus B,k-1).

Here subset allows equality. F(empty,k) = 0, and a nonempty forest with
zero slots is infeasible. The answer is F(V minus {s},d). Every nonempty
forest has exactly one first branch containing its smallest label. Removing
that branch, or removing its root inside H, gives the indicated subproblems.
Conversely any minimizing pieces can be joined because all edges exist and
the budget accounts for the parent edge. Induction proves optimality for
arbitrary additive mask costs, including negative weights.

For m=n-1 nonroot vertices, H examines O(m 2^m) choices. For each slot count
the forest loop examines at most sum_S 2^|S| = 3^m partitions into two parts.
Time is O(m 2^m + K 3^m), memory O(K 2^m), counting constant-time mask,
weight and dictionary operations. K=1 without a binding cap (drop the slot
index), otherwise K=d+1. The independent Prüfer check takes O(n^(n-2) n log n)
time for n>=2 and streams trees in O(n) working memory, for n<=7 only.
"""

from functools import lru_cache
from heapq import heapify, heappop, heappush
from itertools import product
from operator import index


def _parameters(n, s, degree):
    n, s = index(n), index(s)
    if n < 1 or not 0 <= s < n:
        raise ValueError("require n >= 1 and 0 <= s < n")
    if degree is not None:
        degree = index(degree)
        if degree < 0:
            raise ValueError("degree must be nonnegative")
        if degree >= n - 1:
            degree = None
    return n, s, degree


def optimize(n, s, cost, degree=None):
    """Return (minimum sum, parent-first directed edges) rooted at s.

    cost can be a mapping or indexed sequence of finite additive weights.
    Use integers or rationals for exact arithmetic. Ties choose the smallest
    first-branch mask, then the smallest branch root, recursively. A degree
    cap that excludes every tree raises ValueError.
    """
    n, s, degree = _parameters(n, s, degree)
    if degree is not None and degree < 2:
        raise ValueError("no tree satisfies the degree cap")
    child_slots = None if degree is None else degree - 1
    vertices = ((1 << n) - 1) ^ (1 << s)

    @lru_cache(maxsize=None)
    def branch(mask):
        best = None
        remaining = mask
        while remaining:
            bit = remaining & -remaining
            value = forest(mask ^ bit, child_slots)[0]
            if best is None or value < best:
                best, root = value, bit.bit_length() - 1
            remaining ^= bit
        return cost[mask] + best, root

    @lru_cache(maxsize=None)
    def forest(mask, slots):
        if not mask:
            return 0, 0
        if slots == 1:
            return branch(mask)[0], mask
        after = None if slots is None else slots - 1
        first = mask & -mask
        rest = mask ^ first
        extra = 0
        best = None
        while True:
            subset = first | extra
            value = branch(subset)[0] + forest(mask ^ subset, after)[0]
            if best is None or value < best:
                best, choice = value, subset
            if extra == rest:
                return best, choice
            # Ascending submasks of rest, including zero and rest itself.
            extra = (extra - rest) & rest

    edges = []

    def emit(parent, mask, slots):
        while mask:
            subset = forest(mask, slots)[1]
            child = branch(subset)[1]
            edges.append((parent, child))
            emit(child, subset ^ (1 << child), child_slots)
            mask ^= subset
            if slots is not None:
                slots -= 1

    minimum = forest(vertices, degree)[0]
    emit(s, vertices, degree)
    branch.cache_clear()
    forest.cache_clear()
    return minimum, edges


def prufer_trees(n, s, degree=None):
    """Yield every admissible labelled tree rooted at s once, for n <= 7."""
    n, s, degree = _parameters(n, s, degree)
    if n > 7:
        raise ValueError("exhaustive tree enumeration is limited to n <= 7")
    if n == 1:
        yield []
        return
    for code in product(range(n), repeat=n - 2):
        counts = [1] * n
        for v in code:
            counts[v] += 1
        if degree is not None and max(counts) > degree:
            continue
        leaves = [i for i in range(n) if counts[i] == 1]
        heapify(leaves)
        neighbors = [[] for _ in range(n)]
        for v in code:
            u = heappop(leaves)
            neighbors[u].append(v)
            neighbors[v].append(u)
            counts[v] -= 1
            if counts[v] == 1:
                heappush(leaves, v)
        u, v = leaves
        neighbors[u].append(v)
        neighbors[v].append(u)
        edges = []
        queue = [(s, None)]
        for u, parent in queue:
            for v in neighbors[u]:
                if v != parent:
                    queue.append((v, u))
                    edges.append((u, v))
        yield edges


def tree_cost(n, s, cost, edges, degree=None):
    """Independently validate directed edges and price their subtrees."""
    n, s, degree = _parameters(n, s, degree)
    children = [[] for _ in range(n)]
    seen = {s}
    for u, v in edges:
        if not (0 <= u < n and 0 <= v < n) or v in seen:
            raise ValueError("invalid vertex or duplicate parent")
        children[u].append(v)
        seen.add(v)
    if degree is not None and any(len(row) + (i != s) > degree
                                  for i, row in enumerate(children)):
        raise ValueError("degree cap exceeded")
    order = [s]
    for u in order:
        order.extend(children[u])
    if len(order) != n:
        raise ValueError("not a spanning tree rooted at s")
    masks = [1 << i for i in range(n)]
    total = 0
    for u in reversed(order):
        for v in children[u]:
            masks[u] |= masks[v]
            total += cost[masks[v]]
    return total


def test_optimize():
    """Compare the recurrence to exhaustive Prüfer decoding on small graphs."""
    from math import factorial
    from random import Random

    rng = Random(619)
    for n in range(1, 8):
        s = n // 2
        cost = {mask: rng.randint(-50, 50) for mask in range(1, 1 << n)
                if not mask & (1 << s)}
        for degree in (None, 2, 3):
            optimum, edges = optimize(n, s, cost, degree)
            assert tree_cost(n, s, cost, edges, degree) == optimum
            best = None
            count = 0
            for tree in prufer_trees(n, s, degree):
                value = tree_cost(n, s, cost, tree, degree)
                if best is None or value < best:
                    best = value
                count += 1
            assert optimum == best, (n, degree, optimum, best)
            if degree is None:
                assert count == (1 if n == 1 else n ** (n - 2))
            if degree == 2:
                assert count == (1 if n == 1 else factorial(n) // 2)
    assert optimize(4, 2, [0] * 16) == (0, [(2, 0), (2, 1), (2, 3)])
    assert optimize(2, 1, {1: -7}, degree=1) == (-7, [(1, 0)])
    assert optimize(1, 0, {}, degree=0) == (0, [])
    assert list(prufer_trees(3, 0, 1)) == []
    try:
        optimize(3, 0, {}, degree=1)
    except ValueError:
        pass
    else:
        raise AssertionError("degree one should be infeasible at n=3")


if __name__ == "__main__":
    test_optimize()
    print("Tree DP and exhaustive Prüfer comparisons passed.")
