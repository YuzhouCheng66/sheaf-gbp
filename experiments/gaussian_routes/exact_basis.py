"""Recover exact nonnegative certificates on an approximate LP support.

The matrix is a CSR matrix with integer-valued entries.  Only its positive
candidate columns enter elimination.  Floating point is used to choose the
support and to suggest values of free variables, never to certify an equality.
"""
from fractions import Fraction
from heapq import heappop, heappush
from math import gcd, isfinite


def _integer(x):
    v = int(x)
    if v != x:
        raise ValueError('expected integer matrix and right-hand side')
    return v


def _eliminate(rows, rhs, support):
    # Keep the current set of incident rows per live column.  Peel singletons
    # first, then pivot on a shortest row and a sparsest column within it.
    columns = {j: set() for j in support}
    heap = []
    for i, row in enumerate(rows):
        for j in row:
            columns[j].add(i)
        if row:
            heappush(heap, (len(row), i))
        elif rhs[i]:
            raise ValueError('empty row has nonzero target')
    stack = []
    while heap:
        width, i = heappop(heap)
        row = rows[i]
        if len(row) != width:
            continue
        p = min(row, key=lambda j: (len(columns[j]), abs(row[j]), j))
        for j in row:
            columns[j].remove(i)
        a = row.pop(p)
        stack.append((p, a, row, rhs[i]))
        rows[i] = {}
        for k in columns.pop(p):
            dest = rows[k]
            b = dest.pop(p)
            common = gcd(a, b)
            u, v = a // common, b // common
            if u != 1:
                for j in dest:
                    dest[j] *= u
            for j, c in row.items():
                if j not in dest:
                    columns[j].add(k)
                    dest[j] = -v*c
                else:
                    dest[j] -= v*c
                    if not dest[j]:
                        del dest[j]
                        columns[j].remove(k)
            rhs[k] = u*rhs[k] - v*rhs[i]
            if not dest:
                if rhs[k]:
                    raise ValueError('inconsistent support')
                continue
            common = gcd(rhs[k], *dest.values())
            if common > 1:
                rhs[k] //= common
                for j in dest:
                    dest[j] //= common
            heappush(heap, (len(dest), k))
    return stack, tuple(columns)


def _dot(row, values):
    return sum(c*values[j] for j, c in row.items())


def _attempt(matrix, targets, x, support):
    data, idx, ptr = matrix.data, matrix.indices, matrix.indptr
    rows = []
    for i in range(matrix.shape[0]):
        row = {}
        for t in range(ptr[i], ptr[i+1]):
            j = int(idx[t])
            if j in support:
                row[j] = row.get(j, 0) + _integer(data[t])
        rows.append({j: c for j, c in row.items() if c})
    stack, free = _eliminate([r.copy() for r in rows], targets.copy(), support)
    # On a degenerate face, try simple nearby choices of the free coordinates.
    for limit in ([1000000, None, 0] if free else [None]):
        values = {}
        for j in free:
            y = Fraction(float(x[j]))
            values[j] = y if limit is None else (y.limit_denominator(limit)
                                                  if limit else Fraction(0))
        for p, a, row, b in reversed(stack):
            y = (Fraction(b) - _dot(row, values)) / a
            if y < 0:
                break
            values[p] = y
        else:
            if all(_dot(row, values) == b for row, b in zip(rows, targets)):
                return {j: values[j] for j in sorted(values) if values[j] > 0}
    raise ValueError('no nonnegative solution recovered')


def recover(A, rhs, x):
    """Return positive entries of an exact solution of A y = rhs, y >= 0.

    Keys are original column indices, including any slack column. Raises
    ValueError on failure. Failure does not prove infeasibility.
    """
    if A.shape != (len(rhs), len(x)) or not all(map(isfinite, x)):
        raise ValueError('invalid dimensions or nonfinite candidate')
    targets = [_integer(t) for t in rhs]
    matrix = A.tocsr()
    previous = None
    for eps in (1.e-8, 1.e-12, 0.):
        support = {j for j, val in enumerate(x) if val > eps}
        if support == previous:
            continue
        previous = support
        try:
            return _attempt(matrix, targets, x, support)
        except ValueError as exc:
            error = exc
    raise error
